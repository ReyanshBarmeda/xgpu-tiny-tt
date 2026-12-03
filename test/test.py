# SPDX-License-Identifier: Apache-2.0
"""XGPU Tiny tests: an SPI host drives the design only through the Tiny Tapeout pins.

ui_in[0] = SPI SCK, ui_in[1] = SPI CS_N, ui_in[2] = SPI MOSI
uo_out[0] = SPI MISO, uo_out[1] = done, uo_out[2] = busy
SPI mode 0, MSB first. The SPI clock must stay below clk / 10.
"""
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

OP_WR_PROG = 0x01
OP_WR_DATA = 0x02
OP_RD_DATA = 0x03
OP_WR_THREADS = 0x04
OP_START = 0x05
OP_STATUS = 0x07

SCK_HALF_PERIOD = 6  # clk cycles; sck = clk / 12

# C[i] = A[i] + B[i] with A at 0..3, B at 4..7, C at 8..11 (13 instructions)
VECADD_PROGRAM = [
    0b0101000011011110,  # MUL R0, %blockIdx, %blockDim
    0b0011000000001111,  # ADD R0, R0, %threadIdx   ; i = blockIdx * blockDim + threadIdx
    0b1001000100000000,  # CONST R1, #0             ; baseA
    0b1001001000000100,  # CONST R2, #4             ; baseB
    0b1001001100001000,  # CONST R3, #8             ; baseC
    0b0011010000010000,  # ADD R4, R1, R0           ; addr(A[i])
    0b0111010001000000,  # LDR R4, R4
    0b0011010100100000,  # ADD R5, R2, R0           ; addr(B[i])
    0b0111010101010000,  # LDR R5, R5
    0b0011011001000101,  # ADD R6, R4, R5           ; C[i] = A[i] + B[i]
    0b0011011100110000,  # ADD R7, R3, R0           ; addr(C[i])
    0b1000000001110110,  # STR R7, R6
    0b1111000000000000,  # RET
]


class Host:
    def __init__(self, dut):
        self.dut = dut
        self.ui = 0b010  # cs_n high, sck low, mosi low

    def _drive(self, sck=None, cs_n=None, mosi=None):
        for position, value in ((0, sck), (1, cs_n), (2, mosi)):
            if value is not None:
                self.ui = (self.ui & ~(1 << position)) | (int(value) << position)
        self.dut.ui_in.value = self.ui

    def _out(self):
        return int(self.dut.uo_out.value)

    async def frame(self, tx):
        rx = []
        self._drive(cs_n=0)
        await ClockCycles(self.dut.clk, 6)
        for byte in tx:
            value = 0
            for bit in range(7, -1, -1):
                self._drive(mosi=(byte >> bit) & 1)
                await ClockCycles(self.dut.clk, SCK_HALF_PERIOD)
                self._drive(sck=1)
                value = (value << 1) | (self._out() & 1)
                await ClockCycles(self.dut.clk, SCK_HALF_PERIOD)
                self._drive(sck=0)
            rx.append(value)
        await ClockCycles(self.dut.clk, 6)
        self._drive(cs_n=1)
        await ClockCycles(self.dut.clk, 6)
        return rx

    async def write_program(self, words):
        payload = []
        for word in words:
            payload += [(word >> 8) & 0xFF, word & 0xFF]
        await self.frame([OP_WR_PROG, 0] + payload)

    async def write_data(self, values, address=0):
        await self.frame([OP_WR_DATA, address] + list(values))

    async def read_data(self, address, count):
        rx = await self.frame([OP_RD_DATA, address] + [0x00] * count)
        return rx[2:2 + count]

    async def status(self):
        return (await self.frame([OP_STATUS, 0x00]))[1]

    async def run(self, threads, polls=200):
        await self.frame([OP_WR_THREADS, threads])
        await self.frame([OP_START, 1])
        for _ in range(polls):
            if await self.status() & 0b01:
                return
        raise AssertionError("kernel did not finish")


async def bring_up(dut):
    cocotb.start_soon(Clock(dut.clk, 20, unit="ns").start())
    host = Host(dut)
    dut.ena.value = 1
    dut.uio_in.value = 0
    dut.ui_in.value = host.ui
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 10)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 10)
    return host


@cocotb.test()
async def test_reset_and_data_memory(dut):
    host = await bring_up(dut)
    assert await host.status() == 0
    assert int(dut.uo_out.value) == 0
    assert int(dut.uio_oe.value) == 0
    values = [0xA5, 0x00, 0xFF, 0x12]
    await host.write_data(values, address=4)
    assert await host.read_data(4, len(values)) == values


@cocotb.test()
async def test_vector_add(dut):
    host = await bring_up(dut)
    a = [1, 2, 3, 4]
    b = [10, 20, 30, 40]
    await host.write_program(VECADD_PROGRAM)
    await host.write_data(a + b)
    await host.run(threads=4)  # 2 threads per block -> 2 blocks one after the other
    assert int(dut.uo_out.value) >> 1 & 1 == 1, "done pin high"
    assert await host.read_data(8, 4) == [x + y for x, y in zip(a, b)]
