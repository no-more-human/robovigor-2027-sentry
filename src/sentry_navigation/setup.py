import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'sentry_navigation'


def maps_data_files():
    """递归安装 maps/ 下全部地图资源 (pgm/yaml/gitkeep)。"""
    out = []
    for directory, _dirs, files in os.walk('maps'):
        paths = [os.path.join(directory, f) for f in files if not f.endswith('.pcd')]
        if paths:
            out.append((os.path.join('share', package_name, directory), paths))
    return out


setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'behavior_trees'), glob('behavior_trees/*.xml')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ] + maps_data_files(),
    install_requires=['setuptools'],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer='RoboVigor Algorithm Team',
    maintainer_email='captain@robovigor.org',
    description='Nav2 omni MPPI navigation with Keepout filter for RMUL 2027',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'move_to_free = sentry_navigation.move_to_free:main',
        'sim_guard = sentry_navigation.sim_guard:main',
        'send_goal = sentry_navigation.send_goal:main',
        'corner_speed_limiter = sentry_navigation.corner_speed_limiter:main',
        'travel_spin = sentry_navigation.travel_spin:main',
    ]},
)
