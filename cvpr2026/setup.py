from setuptools import find_packages, setup


setup(
    name="taskit-cvpr2026",
    version="0.1.0",
    description="TaskIT core planner for memory-efficient sparse LoRA fine-tuning.",
    packages=find_packages(),
    python_requires=">=3.9",
    extras_require={
        "dev": ["pytest"],
        "torch": ["torch"],
    },
    entry_points={"console_scripts": ["taskit-plan=taskit.cli:main"]},
)
