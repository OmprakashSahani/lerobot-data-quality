import numpy as np
import pytest

from robot_data_quality.kinematics import Chain, cached_urdf_path

# base -> j1 (about z, 1 m up) -> j2 (about y, 1 m along x) -> fixed tip 0.5 m along x.
TOY = """<robot name="toy">
  <link name="base"/><link name="a"/><link name="b"/><link name="tip"/><link name="other"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="a"/>
    <origin xyz="0 0 1" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="j2" type="revolute"><parent link="a"/><child link="b"/>
    <origin xyz="1 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/></joint>
  <joint name="t" type="fixed"><parent link="b"/><child link="tip"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/></joint>
  <joint name="side" type="fixed"><parent link="a"/><child link="other"/>
    <origin xyz="0 9 0"/></joint>
</robot>"""


def test_zero_angles_add_up_the_offsets():
    chain = Chain(TOY, tip="tip")
    assert chain.root == "base"
    assert chain.joint_names == ["j1", "j2"]
    np.testing.assert_allclose(chain.positions([[0, 0]]), [[1.5, 0, 1]], atol=1e-12)


def test_joint_rotations_move_the_tip():
    chain = Chain(TOY, tip="tip")
    # j1 by 90 deg turns the arm from +x to +y; j2 by 90 deg about y points the last 0.5 m down.
    np.testing.assert_allclose(chain.positions([[np.pi / 2, 0], [0, np.pi / 2]]),
                               [[0, 1.5, 1], [1, 0, 0.5]], atol=1e-12)


def test_rpy_offset_rotates_later_links():
    # A fixed yaw of 90 deg before the tip offset sends it along +y instead of +x.
    urdf = TOY.replace('<origin xyz="1 0 0" rpy="0 0 0"/>', '<origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/>')
    np.testing.assert_allclose(Chain(urdf, tip="tip").positions([[0, 0]]), [[1, 0.5, 1]], atol=1e-12)


def test_wrong_number_of_angles_raises():
    with pytest.raises(ValueError):
        Chain(TOY, tip="tip").positions([[0, 0, 0]])


@pytest.mark.skipif(not cached_urdf_path().exists(), reason="pinned DK1 URDF not in the cache")
def test_dk1_follower_tool0_at_zero():
    chain = Chain.from_file(cached_urdf_path())
    assert chain.root == "base_link"
    assert chain.joint_names == [f"joint{i}" for i in range(1, 7)]
    # Sum of the joint offsets from the URDF, all angles zero.
    x = 0.02 - 0.264 + 0.244004 + 0.061868 + 0.032 + 0.158
    z = 0.0615 + 0.0385 + 0.059971 + 0.0425 - 0.0425
    np.testing.assert_allclose(chain.positions(np.zeros((1, 6))), [[x, 0, z]], atol=1e-9)
