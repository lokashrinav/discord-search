#!/bin/bash

# Discord Search - WSL2 Setup Script

set -e

echo "=== Discord Search WSL2 Setup ==="

# Install system dependencies
echo "Installing system dependencies..."
sudo apt update
sudo apt install -y \
    build-essential \
    cmake \
    git \
    libssl-dev \
    pkg-config \
    libfaiss-dev \
    libsqlite3-dev \
    libcurl4-openssl-dev

# Setup vcpkg if not present
if [ ! -d "$HOME/vcpkg" ]; then
    echo "Installing vcpkg..."
    git clone https://github.com/Microsoft/vcpkg.git ~/vcpkg
    ~/vcpkg/bootstrap-vcpkg.sh
else
    echo "vcpkg already installed"
fi

# Create data directory
mkdir -p data

# Build
echo "Building project..."
mkdir -p build
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=~/vcpkg/scripts/buildsystems/vcpkg.cmake
make -j$(nproc)

echo ""
echo "=== Build complete! ==="
echo ""
echo "To run the server:"
echo "  export OPENAI_API_KEY='your-key-here'"
echo "  ./build/discord-search"
echo ""
echo "Then install the userscript from userscript/discord-search.user.js"

