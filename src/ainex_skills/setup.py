from setuptools import find_packages, setup

package_name = 'ainex_skills'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/tracking.launch.py', 'launch/walk_to_target.launch.py']),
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
            'teach_wave = ainex_skills.teach_wave:main',
            'wave_demo = ainex_skills.wave_demo:main',
            'target_tracker = ainex_skills.target_tracker:main',
            'walk_to_target = ainex_skills.walk_to_target:main',
        ],
    },
)
