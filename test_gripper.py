#!/usr/bin/env python3
"""Connect to the UMI gripper and cycle it: open -> close -> open.

Uses the local gripper_driver.py (XL430-W250 / U2D2 on /dev/ttyUSB0).

Width convention for this driver: 0 mm = CLOSED, 80 mm = OPEN.
(Note this is the opposite of pruner_driver.py, where 0 = open.)

Waiting is done here rather than via set_gripper_width(wait=True), because
that loop only exits on reaching tolerance or on the >60% overload latch --
a stall at moderate load would spin forever. Every move here is bounded by
MOVE_TIMEOUT_S, and torque is always disabled on exit.
"""
import sys
import time

import click

from gripper_driver import GripperDriver

OPEN_MM = 80.0
CLOSED_MM = 0.0
TOL_TICKS = 20        # same tolerance the driver uses
MOVE_TIMEOUT_S = 8.0
POLL_S = 0.02

# A move also completes when the jaws stop moving against a physical stop.
# Calibration locates the closed position by DRIVING at 34% PWM until load
# exceeds 30%, which compresses the mechanism further than position-mode
# holding torque can reach -- so closing settles ~40 ticks short of the
# calibrated closed tick and never enters TOL_TICKS. That is correct
# behaviour, not a failure.
STALL_TICKS = 3       # movement below this counts as "not moving"
STALL_WINDOW_S = 0.4  # ... sustained this long means settled
MIN_MOVE_S = 0.3      # ignore settle detection before the move gets going


def move_to(gripper, width_mm, label):
    """Command a width and wait for it, bounded. Returns a result dict."""
    # Mirror the driver's own offset handling so we can compare in tick space,
    # which avoids the +/-5 mm offset confusion in get_state().
    commanded_mm = max(0, width_mm - gripper.offset)
    target_tick = int(gripper.interp_mm2tick(commanded_mm))

    print(f"[{label}] commanding {width_mm:.1f} mm "
          f"(driver applies -{gripper.offset} mm offset -> {commanded_mm:.1f} mm, "
          f"tick {target_tick})")

    t0 = time.time()
    gripper.set_gripper_width(width_mm, wait=False)

    peak_load = 0.0
    outcome = "TIMEOUT"
    last_pos = gripper.get_current_position()
    last_move_t = t0
    while time.time() - t0 < MOVE_TIMEOUT_S:
        pos = gripper.get_current_position()
        load = gripper.get_current_load()
        peak_load = max(peak_load, abs(load))

        if abs(target_tick - pos) <= TOL_TICKS:
            outcome = "reached"
            break

        now = time.time()
        if abs(pos - last_pos) > STALL_TICKS:
            last_pos = pos
            last_move_t = now
        elif (now - last_move_t > STALL_WINDOW_S) and (now - t0 > MIN_MOVE_S):
            outcome = "settled"   # against a physical stop
            break
        time.sleep(POLL_S)

    elapsed = time.time() - t0
    pos = gripper.get_current_position()
    raw_mm = float(gripper.interp_tick2mm(pos))
    reached = outcome in ("reached", "settled")
    note = " (against stop)" if outcome == "settled" else ""
    print(f"         {outcome}{note} in {elapsed:5.2f}s | tick {pos:>6} "
          f"(target {target_tick}) | width {raw_mm:5.1f} mm | peak load {peak_load:5.1f}%")
    if gripper.torque_overload:
        print("         WARNING: torque_overload latched (load exceeded "
              f"{gripper.torque_protection_threshold}%)")
    return {'label': label, 'reached': reached, 'outcome': outcome,
            'elapsed': elapsed, 'tick': pos, 'width_mm': raw_mm,
            'peak_load': peak_load}


def report(gripper, commanded_mm):
    """Print commanded vs driver-space vs measured, so the offset stays visible."""
    tick = gripper.get_current_position()
    driver_mm = float(gripper.interp_tick2mm(tick))
    reported_mm = driver_mm + gripper.offset      # what get_state() would report
    load = gripper.get_current_load()
    print(f"    commanded {commanded_mm:6.1f} mm | driver target "
          f"{max(0.0, commanded_mm - gripper.offset):6.1f} mm | measured jaws "
          f"{driver_mm:6.1f} mm | get_state() would report {reported_mm:6.1f} mm")
    print(f"    tick {tick:>6} | load {load:6.1f}%")


def interactive(gripper):
    """Type a width, watch the jaws go there. For finding the grip width of an object.

    Widths are COMMANDED mm, the same units eval_real_local.py uses. The driver
    subtracts its offset (%.0f mm) before moving, so the jaws land that much tighter --
    both numbers are printed after every move.
    """ % gripper.offset
    span = gripper.gripper_width
    print("\n" + "=" * 70)
    print("interactive gripper control")
    print("=" * 70)
    print(f"  <number>   move to that COMMANDED width in mm "
          f"(jaws end up {gripper.offset:.0f} mm tighter)")
    print(f"  o          open  ({span + gripper.offset:.0f} mm commanded -> jaws {span:.0f} mm)")
    print( "  c          close (0 mm commanded -> jaws against the stop)")
    print( "  +N / -N    step by N mm from the last commanded width")
    print( "  r          re-read state without moving")
    print( "  q          quit")
    print(f"  calibrated span: 0 - {span:.0f} mm jaws\n")

    current = span + gripper.offset   # calibration leaves it open
    while True:
        try:
            raw = input(f"width [{current:.1f} mm]> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        if raw in ("q", "quit", "exit"):
            break
        if raw == "r":
            report(gripper, current)
            continue
        if raw == "o":
            target = span + gripper.offset
        elif raw == "c":
            target = 0.0
        elif raw[0] in "+-" and len(raw) > 1:
            try:
                target = current + float(raw)
            except ValueError:
                print("    ? expected +N or -N")
                continue
        else:
            try:
                target = float(raw)
            except ValueError:
                print("    ? not a number. try a width in mm, o, c, +N, -N, r or q")
                continue

        # commanding past span+offset just saturates at the calibrated open position
        upper = span + gripper.offset
        if target > upper:
            print(f"    clamping {target:.1f} -> {upper:.1f} mm (calibrated maximum)")
            target = upper
        if target < 0.0:
            print(f"    clamping {target:.1f} -> 0.0 mm")
            target = 0.0

        res = move_to(gripper, target, "MOVE ")
        report(gripper, target)
        if res['peak_load'] > 40:
            print(f"    NOTE: peak load {res['peak_load']:.0f}% - squeezing hard or "
                  "against a stop")
        current = target


@click.command()
@click.option('--cycles', default=1, help='Number of close/open cycles.')
@click.option('--settle', default=0.5, help='Seconds to dwell at each position.')
@click.option('--interactive', '-i', 'interactive_mode', is_flag=True, default=False,
              help='Type widths and watch the jaws move, instead of the fixed cycle.')
def main(cycles, settle, interactive_mode):
    print("=" * 70)
    print("UMI gripper test: open -> close -> open")
    print("=" * 70)

    gripper = GripperDriver()
    results = []
    try:
        # Calibration drives the jaws closed in PWM mode to find the stop,
        # then opens. Required: the mm<->tick interpolators do not exist
        # until this runs, and they are not persisted between processes.
        print("\n--- calibrating (drives into the closed stop) ---")
        gripper.calibrate_gripper()

        open_tick = int(gripper.interp_mm2tick(OPEN_MM))
        closed_tick = int(gripper.interp_mm2tick(CLOSED_MM))
        print(f"\ncalibration result: open={open_tick} ticks, "
              f"closed={closed_tick} ticks, span={abs(closed_tick - open_tick)} ticks "
              f"({80.0 / max(abs(closed_tick - open_tick), 1):.4f} mm/tick)")

        if interactive_mode:
            interactive(gripper)
            return 0

        print("\n--- cycling ---")
        results.append(move_to(gripper, OPEN_MM, "OPEN "))
        time.sleep(settle)
        for i in range(cycles):
            results.append(move_to(gripper, CLOSED_MM, "CLOSE"))
            time.sleep(settle)
            results.append(move_to(gripper, OPEN_MM, "OPEN "))
            time.sleep(settle)

    except KeyboardInterrupt:
        print("\ninterrupted by user")
    finally:
        # close() disables torque, then closes the port.
        gripper.close()

    print("\n" + "=" * 70)
    print("summary")
    print("=" * 70)
    for r in results:
        flag = "ok " if r['reached'] else "!! "
        print(f"  {flag}{r['label']}  {r['width_mm']:5.1f} mm  "
              f"{r['elapsed']:5.2f}s  peak load {r['peak_load']:5.1f}%  "
              f"[{r['outcome']}]")
    if results:
        widths = [r['width_mm'] for r in results]
        print(f"\n  travel observed: {min(widths):.1f} mm -> {max(widths):.1f} mm")
    all_ok = results and all(r['reached'] for r in results)
    print(f"\n  RESULT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
