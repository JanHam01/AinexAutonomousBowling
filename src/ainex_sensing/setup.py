from setuptools import find_packages, setup

package_name = 'ainex_sensing'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/camera_ainex07.yaml']),
        ('share/' + package_name + '/launch',
            ['launch/robot_visualization.launch.py']),
        ('share/' + package_name + '/rviz',
            ['rviz/robot_visualization.rviz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='david',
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
            'aruco_detector = ainex_sensing.aruco_detector:main',
            'imu_orientation = ainex_sensing.imu_orientation:main',
            'joint_state_reader = ainex_sensing.joint_state_reader:main',
        ],
    },
)
