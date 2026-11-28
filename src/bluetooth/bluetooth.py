import asyncio
import time
from enum import Enum

from bleak import BleakClient, BleakGATTCharacteristic, BleakScanner
from bleak.backends.device import BLEDevice


class ShockMode(Enum):
    ACCUPUNCTURE = bytes.fromhex("06000309")

class Actions(Enum):
    START = bytes.fromhex("0100090A")
    STOP = bytes.fromhex("01000607")

class DeviceClient:
    def __init__(self, device_address: str = "01:B6:EC:D8:7A:4F", gatt_characteristic: str = "6e401572-b5a3-f393-e0a9-e50e24dcca9e", 
                 initial_level: int = 1, max_level: int = 8, shock_mode: ShockMode = ShockMode.ACCUPUNCTURE):
        self.client: BleakClient = BleakClient(device_address)
        # Device property ID that allows the client to start/stop/adjust shock and intensity
        # gatt == generic attribute
        self.gatt_characteristic: str = gatt_characteristic
        self.initial_level = initial_level
        self.max_level: int = max_level
        self.setup_completed: bool = False
        self.shock_mode: ShockMode = shock_mode

    def notification_handler(self, sender: BleakGATTCharacteristic, data: bytearray):
        print(f"{sender}: {data}")
        
    async def connect(self):
        # Connect to EMS device
        return await self.client.connect()
    
    async def disconnect(self):
        # Disconnect from EMS device
        return await self.client.disconnect()

    async def start(self):
        # Start EMS device
        return await self.client.write_gatt_char(self.gatt_characteristic, Actions.START.value)
    
    async def stop(self):
        # Stop EMS device
        return await self.client.write_gatt_char(self.gatt_characteristic, Actions.STOP.value)

    async def set_mode(self, mode: ShockMode):
        # Set EMS device shock mode (e.g. accupuncture)
        return await self.client.write_gatt_char(self.gatt_characteristic, mode.value)

    # Generate device packet format for level adjustment packet
    def calculate_level_code(self, level: int) -> bytes:
        LEVEL_INCREMENT: int = 1285
        LEVEL_PACKET_OFFSET: int = 3
        LEVEL_PACKET_HEADER: bytes = bytes.fromhex("0300") 
        return LEVEL_PACKET_HEADER + (level * LEVEL_INCREMENT + LEVEL_PACKET_OFFSET).to_bytes(2)
    
    async def set_level(self, level: int):
        # Set EMS power level
        # Max level is 20. Setting limit for safety.
        if (level < 1 or level > self.max_level):
            raise ValueError(f"Level must be between 1 and {self.max_level}")
        
        return await self.client.write_gatt_char(self.gatt_characteristic, 
                                    self.calculate_level_code(level), 
                                    response=False)
        
    async def setup(self, level: int = 1) -> None:
        await self.connect()
        await self.set_mode(self.shock_mode)
        await self.set_level(level)
        self.setup_completed = True
        
    async def shock(self, duration: float = 1.0) -> None:
        if not self.setup_completed:
            raise AttributeError(f"DeviceClient has not been set up yet with setup(). Call setup() first. setup_completed value: {self.setup_completed}")
        await self.start()
        await asyncio.sleep(duration)
        await self.stop()
    


async def main(address):
    try:
        # MacOS stores discovered BLEDevice identifiers as UUIDs instead of device addresses,
        # so we need to utilize the below method for cross-platform compatibility.
        print("Scanning for device...")
        device_info: BLEDevice | None = await BleakScanner.find_device_by_name(address)
        if device_info is None:
            raise ConnectionError("Device was not found. Make sure TENS unit is on.")
        print(f"Found device -> {device_info}")
        
        # Initialize client (not connected yet)
        device_client: DeviceClient = DeviceClient(device_info.address, max_level=16, initial_level=2, shock_mode=ShockMode.ACCUPUNCTURE)
        
        # Clear any lingering connection from past process
        await device_client.disconnect()
        
        print("Connecting to device...")
        await device_client.setup()
        print("Connection successful.")
            
        for c in device_client.client.services.characteristics.values():
            print(f"uuid: {c.uuid}\n\tservice uuid: {c.service_uuid}")
        print(6)

        await device_client.set_mode(ShockMode.ACCUPUNCTURE)
        time.sleep(0.1)
        print(7)
        await device_client.start()
        print(8)
        await device_client.set_level(3)
        print(9)
        time.sleep(2)
        
        await device_client.stop()
        print(10)
    
    finally:
        await device_client.disconnect()
        print(11)
        # TODO: Periodically send packets to keep EMS device on

if __name__ == "__main__":
    asyncio.run(main("easy@home TENS"))
    # Device name in AdvertisementData
    # "easy@home TENS"
    # Device address
    # "01:B6:EC:D8:7A:4F"