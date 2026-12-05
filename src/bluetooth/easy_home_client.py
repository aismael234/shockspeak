import asyncio
from enum import Enum

from bleak import BleakClient, BleakScanner
from bleak.backends.device import BLEDevice

from .device_client import DeviceClient


class ShockMode(Enum):
    ACCUPUNCTURE = bytes.fromhex("06000309")

class _Actions(Enum):
    START = bytes.fromhex("0100090A")
    STOP = bytes.fromhex("01000607")

class EasyHomeClient(DeviceClient):
    def __init__(self, device_address: str = "01:B6:EC:D8:7A:4F", gatt_characteristic: str = "6e401572-b5a3-f393-e0a9-e50e24dcca9e", 
                 initial_level: int = 1, max_level: int = 8, shock_mode: ShockMode = ShockMode.ACCUPUNCTURE):
        self.client: BleakClient | None = None
        # Device property ID that allows the client to start/stop/adjust shock and intensity
        # gatt -> generic attribute
        self.device_address: str = device_address
        self.gatt_characteristic: str = gatt_characteristic
        self.level = initial_level
        self.max_level: int = max_level
        self.setup_completed: bool = False
        self.shock_mode: ShockMode = shock_mode
    

    async def initialize_client(self) -> None:
        device_info: BLEDevice | None = await BleakScanner.find_device_by_name(self.device_address)
        if device_info is None:
            raise ConnectionError("Device was not found. Make sure TENS unit is on.")
        
        self.client = BleakClient(device_info.address)

    async def connect(self):
        # Connect to EMS device
        if not self.client:
            raise RuntimeError("Client first needs to be initialized with initialize_client().")
        return await self.client.connect()
    
    async def disconnect(self):
        # Disconnect from EMS device
        if not self.client:
            raise RuntimeError("Client first needs to be initialized with initialize_client().")
        return await self.client.disconnect()

    async def _start(self):
        # Start EMS device
        if not self.client:
            raise RuntimeError("Client first needs to be initialized with initialize_client().")
        return await self.client.write_gatt_char(self.gatt_characteristic, _Actions.START.value)
    
    async def _stop(self):
        # Stop EMS device
        if not self.client:
            raise RuntimeError("Client first needs to be initialized with initialize_client().")
        return await self.client.write_gatt_char(self.gatt_characteristic, _Actions.STOP.value)

    async def set_mode(self, mode: ShockMode):
        # Set EMS device shock mode (e.g. accupuncture)
        if not self.client:
            raise RuntimeError("Client first needs to be initialized with initialize_client().")
        return await self.client.write_gatt_char(self.gatt_characteristic, mode.value)

    # Generate device packet format for level adjustment packet
    def _calculate_level_code(self, level: int) -> bytes:
        LEVEL_INCREMENT: int = 1285
        LEVEL_PACKET_OFFSET: int = 3
        LEVEL_PACKET_HEADER: bytes = bytes.fromhex("0300") 
        return LEVEL_PACKET_HEADER + (level * LEVEL_INCREMENT + LEVEL_PACKET_OFFSET).to_bytes(2)
    
    async def _set_level(self, level: int):
        if not self.client:
            raise RuntimeError("Client first needs to be initialized with initialize_client().")
        # Set EMS power level
        # Max level is 20. Setting limit for safety.
        if (level < 1 or level > self.max_level):
            raise ValueError(f"Level must be between 1 and {self.max_level}")
        
        return await self.client.write_gatt_char(self.gatt_characteristic, 
                                    self._calculate_level_code(level), 
                                    response=False)
        
    async def setup(self, level: int = 1) -> None:
        await self.connect()
        await self.set_mode(self.shock_mode)
        await self._set_level(level)
        self.setup_completed = True
        
    async def shock(self, duration: float = 1.0, level: int | None = None) -> None:
        if not self.setup_completed:
            raise AttributeError(f"DeviceClient has not been set up yet with setup(). Call setup() first. setup_completed value: {self.setup_completed}")
        if level:
            self.level = level
        await self._start()
        await asyncio.sleep(0.2)
        await self._set_level(self.level)
        await asyncio.sleep(duration)
        await self._stop()
    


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
        easy_home_client: EasyHomeClient = EasyHomeClient(device_info.address, max_level=16, initial_level=2, shock_mode=ShockMode.ACCUPUNCTURE)
        # Clear any lingering connection from past process
        await easy_home_client.disconnect()
        
        print("Connecting to device...")
        await easy_home_client.setup()
        print("Connection successful.")
        
        if easy_home_client.client is None:
            raise RuntimeError("Client needs to be initialized with initialize_client()")
        
        for c in easy_home_client.client.services.characteristics.values():
            print(f"uuid: {c.uuid}\n\tservice uuid: {c.service_uuid}")

        await easy_home_client.set_mode(ShockMode.ACCUPUNCTURE)
        # await asyncio.sleep(0.1)

        await easy_home_client.shock(duration=2)
        await easy_home_client._set_level(5)
    finally:
        await easy_home_client.disconnect()
        # TODO: Periodically send packets to keep EMS device on

if __name__ == "__main__":
    asyncio.run(main("easy@home TENS"))
    # Device name in AdvertisementData
    # "easy@home TENS"
    # Device address
    # "01:B6:EC:D8:7A:4F"