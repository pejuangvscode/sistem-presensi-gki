#!/bin/bash
#
# Start Attendance System for GKI Karawaci
# Script untuk menjalankan sistem presensi dengan mudah
#

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Project directory
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}🏛️  SISTEM PRESENSI GKI KARAWACI${NC}"
echo -e "${BLUE}============================================${NC}"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${RED}❌ Virtual environment not found!${NC}"
    echo -e "${YELLOW}Please run setup first: python3 setup.py${NC}"
    exit 1
fi

# Activate virtual environment
echo -e "${BLUE}📦 Activating virtual environment...${NC}"
source venv/bin/activate

# Check if required packages are installed
echo -e "${BLUE}🔍 Checking dependencies...${NC}"
python -c "import torch, cv2, numpy, yaml; print('✅ All dependencies OK')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Dependencies missing!${NC}"
    echo -e "${YELLOW}Please run setup first: python3 setup.py${NC}"
    exit 1
fi

# Check if camera is available (optional test)
echo -e "${BLUE}📹 Testing camera access...${NC}"
python -c "
import cv2
cap = cv2.VideoCapture(0)
if cap.isOpened():
    print('✅ Camera accessible')
    cap.release()
else:
    print('⚠️  Camera not found - will use video file or default source')
" 2>/dev/null

echo -e "${GREEN}🚀 Starting attendance system...${NC}"
echo -e "${YELLOW}Use Ctrl+C to stop the system${NC}"
echo ""

# Start the system
python main.py "$@"

# Cleanup on exit
echo ""
echo -e "${BLUE}👋 Attendance system stopped${NC}"
echo -e "${BLUE}============================================${NC}"
