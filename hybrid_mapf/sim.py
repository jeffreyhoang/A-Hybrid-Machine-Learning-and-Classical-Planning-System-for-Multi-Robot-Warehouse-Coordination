"""Execute planned paths in POGEMA (the independent check that plans run collision-free) + SVG animation."""
from pogema import AnimationMonitor, GridConfig, pogema_v0

ACTION = {(0, 0): 0, (-1, 0): 1, (1, 0): 2, (0, -1): 3, (0, 1): 4}  # wait, up, down, left, right


def execute_in_pogema(scn, paths, svg_path=None):
    T = max(len(p) for p in paths.values())
    cfg = GridConfig(
        map="\n".join("".join("#" if v else "." for v in row) for row in scn.grid),
        agents_xy=[[int(r), int(c)] for r, c in scn.starts],   # plain ints: numpy ints are rejected
        targets_xy=[[int(r), int(c)] for r, c in scn.goals],
        on_target="finish", collision_system="soft", obs_radius=1, max_episode_steps=T + 5)
    env = pogema_v0(grid_config=cfg)
    if svg_path:
        env = AnimationMonitor(env)
    env.reset()
    mismatches, terminated = 0, [False] * len(paths)
    for t in range(T - 1):
        acts = [ACTION[(p[t + 1][0] - p[t][0], p[t + 1][1] - p[t][1])] if t + 1 < len(p) else 0
                for p in (paths[i] for i in range(len(paths)))]
        _, _, terminated, _, _ = env.step(acts)
        pos = env.grid.get_agents_xy(ignore_borders=True)
        mismatches += sum(1 for i, p in paths.items()                 # is_active is a dict
                          if env.grid.is_active[i] and t + 1 < len(p) and tuple(pos[i]) != p[t + 1])
    if svg_path:
        env.save_animation(svg_path)
    return {"mismatches": mismatches, "finished": int(sum(terminated))}
