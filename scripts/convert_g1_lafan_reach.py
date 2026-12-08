"""Convert a trusted UFO G1 LaFAN PKL to mjlab reach training data.

Run with the UFO Python environment, which provides joblib and SciPy.
"""

import argparse
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import joblib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def convert_clip(
  clip: dict, joint_names: list[str], rate_hz: int
) -> tuple[np.ndarray, ...]:
  position = np.asarray(clip["root_trans_offset"], dtype=np.float64)
  source_quaternion = clip["root_rot"] if "root_rot" in clip else clip["root_quat"]
  quaternion = np.asarray(source_quaternion, dtype=np.float64)
  source_joints = clip["dof_pos"] if "dof_pos" in clip else clip["dof"]
  joints = np.asarray(source_joints, dtype=np.float64)
  if "joint_names" in clip:
    names = list(clip["joint_names"])
    if len(names) != 29 or set(names) != set(joint_names):
      raise ValueError("Clip joint names do not match the UFO G1 model.")
    joints = joints[:, [names.index(name) for name in joint_names]]
  fps = float(clip["fps"])
  frames = len(position)
  if (
    not np.isfinite(fps)
    or fps <= 0.0
    or frames < 2
    or position.shape != (frames, 3)
    or quaternion.shape != (frames, 4)
    or joints.shape != (frames, 29)
    or not all(np.isfinite(value).all() for value in (position, quaternion, joints))
  ):
    raise ValueError("Invalid position, orientation, joint angles, or frame rate.")

  input_time = np.arange(frames) / fps
  intervals = (frames - 1) * rate_hz / fps
  # Uneven input FPS can leave a fractional last control step.
  output_time = np.minimum(
    np.arange(int(np.floor(intervals + 1e-9)) + 1) / rate_hz, input_time[-1]
  )
  if len(output_time) < 2:
    raise ValueError("Clip is shorter than one control step.")
  position = np.stack(
    [np.interp(output_time, input_time, axis) for axis in position.T], axis=-1
  )
  joints = np.stack(
    [np.interp(output_time, input_time, angle) for angle in joints.T], axis=-1
  )
  # UFO uses xyzw. MuJoCo uses wxyz for the floating base.
  rotation = Slerp(input_time, Rotation.from_quat(quaternion))(output_time)
  root_pose = np.column_stack((position, rotation.as_quat()[:, [3, 0, 1, 2]]))
  interval_omega_w = (rotation[1:] * rotation[:-1].inv()).as_rotvec() * rate_hz
  omega_w = np.concatenate(
    (
      interval_omega_w[:1],
      0.5 * (interval_omega_w[:-1] + interval_omega_w[1:]),
      interval_omega_w[-1:],
    )
  )
  root_vel = np.column_stack((np.gradient(position, axis=0) * rate_hz, omega_w))
  joint_vel = np.gradient(joints, axis=0) * rate_hz
  return root_pose, root_vel, joints, joint_vel


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("input", type=Path, help="Trusted UFO-format G1 LaFAN PKL")
  parser.add_argument("output", type=Path, help="Output NPZ")
  parser.add_argument("--ufo-g1-xml", required=True, type=Path, help="UFO g1_29dof.xml")
  parser.add_argument("--rate-hz", type=int, default=50, help="mjlab control frequency")
  args = parser.parse_args()
  if args.rate_hz <= 0 or args.output.suffix != ".npz" or args.output.exists():
    parser.error("Use a positive control frequency and a new .npz output path.")
  worldbody = ElementTree.parse(args.ufo_g1_xml).find("worldbody")
  if worldbody is None:
    parser.error("Expected a G1 MuJoCo XML with a worldbody.")
  joint_names = [
    joint.attrib["name"]
    for joint in worldbody.iter("joint")
    if joint.get("type", "hinge") == "hinge"
  ]
  if len(joint_names) != 29 or len(set(joint_names)) != 29:
    parser.error("Expected a UFO G1 MuJoCo XML with 29 unique hinge joints.")
  clips = joblib.load(args.input)
  if not isinstance(clips, dict) or not clips:
    parser.error("Expected a nonempty UFO dictionary of named LaFAN clips.")
  converted = []
  for name, clip in clips.items():
    try:
      converted.append(convert_clip(clip, joint_names, args.rate_hz))
    except (KeyError, TypeError, ValueError) as exc:
      raise ValueError(f"Could not convert UFO motion {name!r}: {exc}") from exc
  root_pose, root_vel, joints, joint_vel = (
    np.concatenate(column).astype(np.float32) for column in zip(*converted, strict=True)
  )
  # Keep clip lengths so AMP never samples a transition across a clip boundary.
  # Publish a complete file and keep any output produced by a concurrent run.
  with tempfile.NamedTemporaryFile(dir=args.output.parent) as output:
    np.savez(
      output,
      root_pose=root_pose,
      root_vel=root_vel,
      joint_pos=joints,
      joint_vel=joint_vel,
      joint_names=joint_names,
      clip_lengths=[len(clip[0]) for clip in converted],
      frame_dt=1.0 / args.rate_hz,
    )
    output.flush()
    args.output.hardlink_to(output.name)
  print(
    f"Converted {len(clips)} G1 clips, {len(root_pose)} frames at {args.rate_hz} Hz"
  )


if __name__ == "__main__":
  main()
