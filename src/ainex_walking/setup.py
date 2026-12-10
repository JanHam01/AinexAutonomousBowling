from glob import glob

from setuptools import find_packages, setup

package_name = 'ainex_walking'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Wenlan Shen',
    maintainer_email='wenlan.shen@tum.de',
    description='AiNex walking engine (port of the ROBOTIS OP3 walking module) and walking node',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'walking_node = ainex_walking.walking_node:main',
        ],
    },
)
