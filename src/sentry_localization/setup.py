from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'sentry_localization'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer='RoboVigor Algorithm Team',
    maintainer_email='captain@robovigor.org',
    description='Point-LIO odometry config and ICP relocalization (map->odom)',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'relocalizer_node = sentry_localization.relocalizer_node:main',
        'odin_map_client = sentry_localization.odin_map_client:main',
    ]},
)
