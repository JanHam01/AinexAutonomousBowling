# Usage: source setup_ws.sh --robot-id <id>
# Exports ROBOT_ID, launch files and nodes take the robot id from it.

# Parse arguments (always re-select the robot, do not keep the id of a previous call)
ROBOT_ID=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --robot-id)
      if [[ -n "${2:-}" && ! "$2" =~ ^- ]]; then
        ROBOT_ID="$2"
        shift 2
      else
        echo "Error: --robot-id requires a value"
        return 1
      fi
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: source setup_ws.sh --robot-id <id>"
      return 1
      ;;
  esac
done

# Enforce required argument
if [[ -z "$ROBOT_ID" ]]; then
  echo "Error: --robot-id is required"
  echo "Usage: source setup_ws.sh --robot-id <id>"
  return 1
fi

# Optional: validate it's numeric
if ! [[ "$ROBOT_ID" =~ ^[1-7]$ ]]; then
  echo "Error: robot-id must be a number between 1-7"
  ROBOT_ID=""
  return 1
fi

echo "Setting up environment for robot ${ROBOT_ID}..."

## Environment configureation
source /opt/ros/jazzy/setup.bash
source install/setup.bash

export ROBOT_ID
export ROS_DOMAIN_ID=4${ROBOT_ID}
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
