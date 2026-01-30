#!/bin/bash
# Discord Search Server Startup Script

cd "$(dirname "$0")"

# Load environment variables from config.env file
if [ -f config.env ]; then
    export $(grep -v '^#' config.env | xargs)
    echo "✓ Loaded config.env"
fi

# Start the server
./build/discord-search "$@"

