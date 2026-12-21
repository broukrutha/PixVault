"""Face-protection methods. See each module's docstring for what it does and its limits."""

from pixvault.protectors.amt_gan import AMTGANProtector
from pixvault.protectors.base import DEFAULT_EPSILON, BaseProtector
from pixvault.protectors.combined import CombinedProtector
from pixvault.protectors.fawkes import FawkesProtector
from pixvault.protectors.lowkey import LowKeyProtector
from pixvault.protectors.ulixes import UlixesProtector

PROTECTORS: dict[str, type[BaseProtector]] = {
    "fawkes": FawkesProtector,
    "lowkey": LowKeyProtector,
    "amt_gan": AMTGANProtector,
    "ulixes": UlixesProtector,
    "combined": CombinedProtector,
}

__all__ = [
    "DEFAULT_EPSILON",
    "PROTECTORS",
    "AMTGANProtector",
    "BaseProtector",
    "CombinedProtector",
    "FawkesProtector",
    "LowKeyProtector",
    "UlixesProtector",
]
