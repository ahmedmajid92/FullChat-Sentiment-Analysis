from setuptools import setup, find_packages

setup(
    name="llm_Chat_Sentiment_analysis",
    version="0.1.0",
    author="Ahmed",
    author_email="ahmed1992madrid@gmail.com",
    description="A chat sentiment analysis system that detects sentiment and language in user messages.",
    long_description=open('README.md').read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/llm_Chat_Sentiment_analysis",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "transformers",
        "torch",
        "nltk",
        "spacy",
        "langdetect"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.6',
)