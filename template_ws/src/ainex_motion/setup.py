from setuptools import find_packages, setup

package_name = 'ainex_motion'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/postures.yaml', 'config/fall_recovery.yaml']),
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
            'motion_test = ainex_motion.motion_test:main',
            'head_sine = ainex_motion.head_sine:main',
            'recovery_test = ainex_motion.recovery_test:main',
        ],
    },
)
