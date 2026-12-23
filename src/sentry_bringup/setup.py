from glob import glob
import os
from setuptools import find_packages, setup

package_name = "sentry_bringup"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "navigation_ceasefire = sentry_bringup.navigation_ceasefire:main",
    ]},
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="RoboVigor Algorithm Team",
    maintainer_email="captain@robovigor.org",
    description="Dual Orin Nano bringup launches for RMUL 2027 Sentry.",
    license="Apache-2.0",
)
