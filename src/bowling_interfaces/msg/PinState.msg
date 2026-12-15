# State of one pin slot. Pin numbering is standard bowling, seen from the
# robot: 1 front, 2-3 second row (left to right), 4-6 third row, 7-10 back row.
uint8 STANDING=0
uint8 DOWN=1      # slot visible, no standing pin in it
uint8 UNKNOWN=2   # slot not visible (hidden behind a standing pin, or out of view)

uint8 id                         # 1..10
uint8 state
geometry_msgs/Point position     # slot position in the parent message's header.frame_id [m]
float32 confidence               # fraction of recent frames that agreed with `state` (0..1)
