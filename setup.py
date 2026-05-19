"""
Setup script for Air Alphabet Recognition System
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages from requirements.txt"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Successfully installed all requirements!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = ["models", "data", "logs"]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"📁 Created directory: {directory}")
        else:
            print(f"📁 Directory already exists: {directory}")

def main():
    """Main setup function"""
    print("🚀 Setting up Air Alphabet Recognition System...")
    
    # Create directories
    create_directories()
    
    # Install requirements
    if install_requirements():
        print("\n✅ Setup completed successfully!")
        print("\nRun the web application with:")
        print("uvicorn api_server:app --reload")
    else:
        print("\n❌ Setup failed. Please check the error messages above.")

if __name__ == "__main__":
    main()
