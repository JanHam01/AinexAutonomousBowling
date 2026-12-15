# State of all ten pin slots, published by perception on /perception/pins.
# Positions are the fixed slot positions of the pin holder, expressed in
# header.frame_id (normally "lane").
std_msgs/Header header

bool rack_locked                 # false until the holder pose is known (marker seen / rack fitted)
geometry_msgs/Pose2D rack_pose   # head-pin slot (pin 1) and lane heading in header.frame_id
PinState[] pins                  # always 10 entries, ordered by id 1..10
uint8 num_standing               # number of pins with state STANDING
uint8[] standing_ids             # ids whose state is STANDING
uint8[] unknown_ids              # ids whose state is UNKNOWN (hidden behind a standing pin)

# Raw image-level counts of the current frame (debugging only)
uint16 num_standing_blobs
uint16 num_fallen_blobs
