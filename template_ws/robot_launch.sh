#!/usr/bin/env bash
# Launch the robot stack over ssh
#
#   ./robot_launch.sh --robot-id <id> [start|stop|calib]
#
# start (default) runs the stack in this terminal, Ctrl-C stops it. stop cleans
# up a stack left running after a dropped connection (start does that too).
# calib (joint calibration server instead of the stack) needs the admin key.
set -euo pipefail

ROBOT_ID=""
CMD="start"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --robot-id)
      if [[ -n "${2:-}" && ! "$2" =~ ^- ]]; then
        ROBOT_ID="$2"
        shift 2
      else
        echo "Error: --robot-id requires a value"
        exit 1
      fi
      ;;
    start|stop|calib)
      CMD="$1"
      shift
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: $0 --robot-id <id> [start|stop|calib]"
      exit 1
      ;;
  esac
done

# Enforce required argument
if [[ -z "$ROBOT_ID" ]]; then
  echo "Error: --robot-id is required"
  echo "Usage: $0 --robot-id <id> [start|stop|calib]"
  exit 1
fi

# Optional: validate it's numeric
if ! [[ "$ROBOT_ID" =~ ^[1-7]$ ]]; then
  echo "Error: robot-id must be a number between 1-7"
  exit 1
fi

KEY="$HOME/.config/ainex/ainex0${ROBOT_ID}"
[[ -f "$KEY" ]] || KEY="$HOME/.ssh/ainex0${ROBOT_ID}"
if [[ ! -f "$KEY" ]]; then
  echo "Error: no ssh key ~/.config/ainex/ainex0${ROBOT_ID} or ~/.ssh/ainex0${ROBOT_ID}"
  exit 1
fi

echo "Robot ${ROBOT_ID}: ${CMD}"
exec ssh -tt -i "$KEY" -o IdentitiesOnly=yes \
  "ainexrps@192.168.50.20${ROBOT_ID}" ainex_launch.sh "${CMD}"
