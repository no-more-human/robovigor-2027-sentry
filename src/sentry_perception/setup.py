from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'sentry_perception'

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
    zip_safe=True,
    maintainer='RoboVigor Algorithm Team',
    maintainer_email='captain@robovigor.org',
    description='Dual lidar TF projection, body crop and obstacle fusion',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'sim_dual_scan = sentry_perception.sim_dual_scan:main',
        'cloud_fusion_node = sentry_perception.cloud_fusion_node:main',
    ]},
)
