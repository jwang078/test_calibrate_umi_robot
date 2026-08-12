#!/usr/bin/env python
"""Read (and optionally clear) the gripper servo's latched hardware fault.

The XL430 sets a bit in Hardware Error Status (register 70) when something
trips -- low/high input voltage, overheating, encoder fault, electrical
shock, or overload -- and then refuses most commands (every write returns
"Error 2: [RxPacketError] Hardware error occurred") until it is rebooted or
power-cycled. This script says WHICH bit tripped, plus the live input
voltage and temperature so a power-supply mixup is obvious immediately.

    python gripper_fault.py            # read-only: decode the fault
    python gripper_fault.py --reboot   # also send the REBOOT instruction

Reboot clears the latch, not the cause: if the supply is wrong the fault
comes right back, and a jammed jaw will re-trip overload on the next grasp.
Torque is off after a reboot, so the jaws are free until the next run.
"""
import click
import dynamixel_sdk as dynamixel

DEVICENAME = '/dev/ttyUSB0'
BAUDRATE = 57600
DXL_ID = 1
PROTOCOL_VERSION = 2.0

ADDR_HARDWARE_ERROR_STATUS = 70   # 1 byte
ADDR_PRESENT_INPUT_VOLTAGE = 144  # 2 bytes, 0.1 V units
ADDR_PRESENT_TEMPERATURE = 146    # 1 byte, deg C

# XL430-W250 hardware error status bits
# https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/#hardware-error-status
FAULT_BITS = {
    0: 'Input Voltage Error (supply outside 6.5-12 V range)',
    2: 'Overheating Error',
    3: 'Motor Encoder Error',
    4: 'Electrical Shock Error',
    5: 'Overload Error (sustained load over the limit, e.g. jammed jaws)',
}


@click.command()
@click.option('--reboot', is_flag=True, default=False,
              help='Send the REBOOT instruction after reading, clearing the latch.')
def main(reboot):
    port = dynamixel.PortHandler(DEVICENAME)
    if not port.openPort():
        raise SystemExit(f'could not open {DEVICENAME}')
    if not port.setBaudRate(BAUDRATE):
        raise SystemExit('could not set baudrate')
    ph = dynamixel.PacketHandler(PROTOCOL_VERSION)

    def read(addr, nbytes, label, scale=1.0, unit=''):
        fn = {1: ph.read1ByteTxRx, 2: ph.read2ByteTxRx}[nbytes]
        val, comm, err = fn(port, DXL_ID, addr)
        if comm != dynamixel.COMM_SUCCESS:
            print(f'{label}: comm error: {ph.getTxRxResult(comm)}')
            return None
        # err carries the alert bit while a fault is latched; the value is still valid
        print(f'{label}: {val * scale:g}{unit}')
        return val

    status = read(ADDR_HARDWARE_ERROR_STATUS, 1, 'Hardware Error Status (reg 70)')
    if status is not None:
        if status == 0:
            print('  no fault latched')
        for bit, meaning in FAULT_BITS.items():
            if status & (1 << bit):
                print(f'  bit {bit} SET: {meaning}')
    read(ADDR_PRESENT_INPUT_VOLTAGE, 2, 'Present Input Voltage', 0.1, ' V')
    read(ADDR_PRESENT_TEMPERATURE, 1, 'Present Temperature', 1, ' C')

    if reboot:
        comm, err = ph.reboot(port, DXL_ID)
        if comm != dynamixel.COMM_SUCCESS:
            print('reboot failed:', ph.getTxRxResult(comm))
        else:
            print('rebooted; fault latch cleared, torque is OFF')
    port.closePort()


if __name__ == '__main__':
    main()
