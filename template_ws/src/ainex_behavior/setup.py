from setuptools import find_packages, setup

package_name = 'ainex_behavior'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/behavior.launch.py', 'launch/pick_and_place.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hrs2026',
    maintainer_email='davidkreismann@gmx.de',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'behavior = ainex_behavior.behavior:main',
            'parts_test = ainex_behavior.parts_test:main',
            'fall_recovery = ainex_behavior.fall_recovery:main',
            'pick_and_place = ainex_behavior.pick_and_place:main',
        ],
    },
)
