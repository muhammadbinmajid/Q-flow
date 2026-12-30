from __future__ import annotations

import random

from app.core.venue import Venue

def generate_venue(num_groups: int, seed: int, num_exits: int | None = None,
                   tightness: float = 0.85) -> Venue:

    if num_groups < 1:
        raise ValueError("num_groups must be at least 1.")
    rng = random.Random(seed)
    num_exits = num_exits or max(2, min(4, (num_groups + 1) // 2 + 1))


    v = Venue(f"Synthetic {2 * num_groups}q #{seed}",
              description=f"Generated: {num_groups} groups, {num_exits} exits, seed {seed}.")
    exits = [f"Exit {chr(65 + e)}" for e in range(num_exits)]
    sizes = [rng.randint(80, 200) for _ in range(num_groups)]
    total = sum(sizes)

    even_share = total / num_exits
    for e, name in enumerate(exits):
        cap = int(round(even_share * (1 / tightness) * rng.uniform(0.9, 1.1), -1))
        v.add_location(name, "exit", capacity=cap, x=760, y=60 + e * (380 / max(num_exits - 1, 1)))

    popular = rng.randrange(num_exits)
    for g in range(num_groups):
        zone = f"Zone {g + 1}"
        v.add_location(zone, "zone", x=120 + (g % 4) * 140, y=60 + (g // 4) * 140)
        near = popular if rng.random() < 0.7 else rng.randrange(num_exits)
        far = rng.choice([e for e in range(num_exits) if e != near])
        near_len = rng.randint(10, 25)
        v.add_route(zone, exits[near], capacity=rng.randint(150, 300), length=near_len)
        v.add_route(zone, exits[far], capacity=rng.randint(150, 300), length=near_len + rng.randint(5, 20))
        v.add_group(f"Group {g + 1}", zone, sizes[g])
    return v
