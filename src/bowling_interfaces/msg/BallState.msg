# Ball on the lane, published by perception on /perception/ball.
std_msgs/Header header           # frame_id = "lane"

bool detected                    # false: ball not in view; the other fields keep the last value
geometry_msgs/Point position     # ball centre on the floor (z = ball radius) [m]
geometry_msgs/Vector3 velocity   # estimated from the last frames, zero when resting [m/s]
bool moving                      # true while |velocity| is above a small threshold
float32 confidence               # 0..1
