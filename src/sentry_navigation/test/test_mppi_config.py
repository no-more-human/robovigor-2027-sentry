from pathlib import Path

import yaml


def test_controller_matches_costmap_and_chassis():
    path = Path(__file__).resolve().parents[1] / "config" / "nav2_omni_mppi.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    local = cfg["local_costmap"]["local_costmap"]["ros__parameters"]
    controller = cfg["controller_server"]["ros__parameters"]
    assert controller["odom_topic"] == "/chassis/odom"
    assert local["robot_radius"] > 0
    assert not local.get("footprint")
    assert controller["FollowPath"]["CostCritic"]["consider_footprint"] is False
