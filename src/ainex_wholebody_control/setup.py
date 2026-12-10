from glob import glob

from setuptools import find_packages, setup

package_name = 'ainex_wholebody_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Wenlan Shen',
    maintainer_email='wenlan.shen@tum.de',
    description='Tutorial 5: floating-base model and whole-body Cartesian control of the AiNex',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'model_viz = ainex_wholebody_control.model_viz_node:main',
            'wholebody_controller = ainex_wholebody_control.wholebody_controller_node:main',
            'grasp = ainex_wholebody_control.grasp_node:main',
            'gripper_test = ainex_wholebody_control.gripper_test:main',
            'cube_sim = ainex_wholebody_control.cube_sim_node:main',
            'reach_map = ainex_wholebody_control.reach_map:main',
        ],
    },
)
