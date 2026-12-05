
from typing import Protocol


class DeviceClient(Protocol):
    
    async def setup(self) -> None:
        ...
    async def shock(self, duration: float, level: int) -> None:
        ...