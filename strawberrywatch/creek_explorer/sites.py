"""The ten public sites, in the order the water flows, with the names the pages use."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    store_id: str
    name: str
    short: str
    group: str


SOUTH_FORK, NORTH_FORK, BELOW = "South Fork", "North Fork", "Below the forks"
GROUPS = (SOUTH_FORK, NORTH_FORK, BELOW)

SITES = (
    Site("botanical_garden", "Botanical Garden", "Botanical Garden", SOUTH_FORK),
    Site("south_fork_0", "South Fork 0, Women's Faculty Club", "South Fork 0", SOUTH_FORK),
    Site("south_fork_1", "South Fork 1, Stephens Hall", "South Fork 1", SOUTH_FORK),
    Site("south_fork_2", "South Fork 2, below Sather Gate", "South Fork 2", SOUTH_FORK),
    Site("south_fork_3", "South Fork 3, Weill Hall", "Weill Hall", SOUTH_FORK),
    Site("kingman_hall", "Kingman Hall Garden", "Kingman Hall Garden", NORTH_FORK),
    Site("university_house", "University House", "University House", NORTH_FORK),
    Site("north_fork_0", "North Fork 0, Giannini Hall", "North Fork 0", NORTH_FORK),
    Site("scnf010", "North Fork 1, Wickson Footbridge", "Wickson Footbridge", NORTH_FORK),
    Site("oxford", "Oxford Street", "Oxford Street", BELOW),
)
# No codornices. It's on another creek, and the pages don't show it.
BY_ID = {site.store_id: site for site in SITES}

WEILL_HALL = BY_ID["south_fork_3"]
WICKSON = BY_ID["scnf010"]
# Depth for This week, Weill Hall first, then the next core site upstream with readings
DEPTH_SITES = (WEILL_HALL, BY_ID["south_fork_2"], BY_ID["south_fork_1"])
# Run by Balance Hydrologics. No number for a core site may depend on them.
BALANCE = ("university_house", "oxford")


def in_group(group):
    """The sites of one group, upstream first."""
    return [site for site in SITES if site.group == group]
