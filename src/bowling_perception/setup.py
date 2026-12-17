from setuptools import find_packages, setup

package_name = 'bowling_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/pin_colors.yaml']),
        ('share/' + package_name + '/config', ['config/lane.yaml']),
        ('share/' + package_name + '/config', ['config/pin_detector.yaml']),
        ('share/' + package_name + '/config', ['config/rack_layout.yaml']),
        ('share/' + package_name + '/config', ['config/ball_detector.yaml']),
        ('share/' + package_name + '/launch', ['launch/look_for_pins.launch.py']),
        ('share/' + package_name + '/launch', ['launch/localize_robot.launch.py']),
        ('share/' + package_name + '/launch', ['launch/perception.launch.py']),
        ('share/' + package_name + '/launch', ['launch/ball.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hrs2026',
    maintainer_email='janhampel01@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'pin_detector = bowling_perception.pin_detector_node:main',
            'hsv_tuner = bowling_perception.hsv_tuner:main',
            'pin_image_detector = bowling_perception.pin_image_detector:main',
            'pin_search = bowling_perception.pin_search:main',
            'robot_localizer = bowling_perception.robot_localizer:main',
            'head_look_at = bowling_perception.head_look_at:main',
            'ball_detector = bowling_perception.ball_detector:main',
        ],
    },
)
