See [Hardware findings and active configuration](HARDWARE_FINDINGS.md) for the current measured results and selected motor settings.

## Current status after the full attempt

`outputs/hardware_pickup/20261025T202219Z/result.json` is the untouched raw
controller record. It reported success, but the user confirmed the block stayed
on the checkerboard and the fingers pushed into the table. The adjacent
`outcome.json` records that confirmed failure. At VERIFY the commanded jaw was
0.4814 rad and measured jaw was 0.4889 rad, nearly the open target. This false
positive exposed both the stalled-jaw command progression bug and a verifier
that accepted an open jaw.

The shared close loop now advances from its previous command, and the hardware
adapter bounds arm error against measured positions while bounding jaw command
increments against the previous jaw command. Grip resistance requires a closed
command, measured position near the calibrated 29 mm width, command-versus-
measured resistance, and arm tracking. It remains a pickup proxy; visual
confirmation is recorded separately.

CAD fingertip projections still disagree with the visible physical tips. The
rough image fit is unvalidated, so no height correction was applied. Full
`--execute` pickup now exits before connecting to hardware unless
`config/calibration/wrist_fingertip_geometry.json` says the active collision
geometry matches the physical fingers and the `gripperframe` camera transform
is preserved. Plan-only and `--pregrasp-only` remain available.

The contact datum must be a plane whose equation is known in the current robot
base frame. `table_plane.json` is valid only while the robot base remains in its
calibrated mounting; a floor plane's orientation alone is insufficient if the
base has moved. At the calibrated 29 mm jaw opening, both physical tips should
lightly touch the same plane with the block clear of the tip-to-plane junctions.
With torque disabled, place them there without pressing into the surface.

`scripts/diagnose_fingertip_geometry.py capture` reads the current joint pose
and wrist-camera image without sending motor commands. Its `fit` mode maps
selected image pixels into `gripperframe`; the result is only a candidate until
the image visibly identifies both physical contact points and the collision
shape is checked. The capture does not move the arm or establish contact.

On 2026-10-25, torque was disabled at the user's request and all six
`Torque_Enable` registers read zero. A read-only capture was saved at
`outputs/hardware_fingertip_geometry/20261025T205054Z/capture.json`. It records
the jaw at 0.1744 rad (about 29 mm) and the gripperframe origin 20.2 mm above
the configured tabletop plane. The block obscures the fingertip/plane junctions
in that image, so no geometry correction was accepted from it; the active
fingertip calibration remains unvalidated.

# First physical pickup attempt

Shared RGB perception, ray/plane geometry, optimizer and staged controller are
used by `scripts/hardware_pickup.py`. Motor conversions, gripper mapping,
command bounds and stop/hold behavior live in `pickup/adapters/so101_hardware.py`.
The physical launcher defaults to planning only. `--execute --pregrasp-only`
enables torque for an above-table commissioning move. Full descent also requires
the fingertip geometry record to be validated. q/Esc in the pickup window or
Ctrl+C stops and holds. Disconnect leaves torque enabled after execution to
hold the arm/object. For manual setup, disable torque first and verify all six
`Torque_Enable` registers read zero; the pickup scripts do not turn torque off.

Active target: light-purple prism, 14 mm high and 29 mm wide. Camera intrinsics,
mount transform, joint offsets and table plane come from `config/calibration`.
`wrist_gripper_mapping.json` records the encoder reading with the 29 mm block
lightly seated between the fingers; model opening is derived from the modeled
finger-tip gap, with angular scale from the calibrated motor encoder range.
This is a single-width mapping, not a measured full jaw geometry calibration.

Hardware arrival tolerance is 3 degrees after 2 seconds settling. Simulation
keeps its existing 0.025 rad tolerance and no settling pause. Pregrasp is 120 mm
above contact, last camera observation at 100 mm, lift 40 mm, acceleration
0.4 rad/s² and model clearance 5 mm. High-clearance travel reaches 0.35 rad/s;
the speed tapers to 0.08 rad/s in the final 40 mm. Jaw closure remains at
0.15 rad/s. The longer observation distance keeps the long prism in view.

Planning uses MuJoCo's libccd distance backend: native CCD in installed 3.8.1
returned false zero box distances that changed under rigid base rotations.
`tests/test_pickup_clearance.py` covers the observed failure. Simulation physics
itself is unchanged.

A first attempt stopped during PREGRASP at the original 1.4-degree tolerance.
A second attempt with 3-degree tolerance also stopped before descent/closure:
`outputs/hardware_pickup/20261025T195513Z/result.json` records shoulder error
3.33 degrees and elbow error 1.63 degrees. FK of commanded versus measured pose
shows 17.6 mm total position error (16.9 mm vertically lower than commanded).
This is tracking error, not the calibrated stationary-board consistency error.

Read-only diagnosis afterward: all motors use P=16, I=0, D=32. Arm torque limits
are 1000, gripper RAM torque limit 300 for this attempt. Gains were not changed.
Torque was later disabled at the user's request and verified off on all six
motors before manual geometric setup. Improve measured tracking before
attempting descent; simply accepting larger error risks table contact.

If an attempt reaches VERIFY, the jaw verifier checks that closure was commanded,
that measured jaw position is near the 29 mm reference, that the jaw resisted
the closing command, and that arm tracking remained within bounds. This proxy
does not prove object lift. Hardware output reports sequence completion, proxy
checks, and visual confirmation separately. The latest attempt is user-confirmed
failed; do not cite the raw `success: true` as a pickup.


The tracking investigation selected shoulder/elbow P=32, I=1, D=32, stored in
`config/calibration/wrist_motor_control.json` and applied by the hardware adapter
on enable. The pregrasp-only integrated verification subsequently passed.
See the findings document for raw experiment references and remaining limits.
