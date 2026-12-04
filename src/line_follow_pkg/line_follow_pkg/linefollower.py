import os
import rclpy
import cv2
import numpy as np

from concurrent.futures import ThreadPoolExecutor
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rosgraph_msgs.msg import Clock
from cv_bridge import CvBridge

from line_follow_pkg.colour_line_detection import detect_red_in_right_third
from line_follow_pkg.colour_line_detection import detect_pink_in_frame
from line_follow_pkg.colour_line_detection import pink_stats
from line_follow_pkg.colour_line_detection import pink_angle
from line_follow_pkg.pedestrian_detection import (
    PedestrianTracker, blue_mask, find_pedestrian, draw_debug)
from line_follow_pkg.motion_detection import CarPassTracker
from line_follow_pkg.desert_line_detection import line_mask
from line_follow_pkg.frame_detection import PhotoTaker
from line_follow_pkg.score_publisher import ClueClassifier, timer_message, START_ID, STOP_ID

# states
GO = 'GO'        # normal line following
STOP = 'STOP'    # stop trigger
WAIT = 'WAIT'    # stopped, waiting for the pedestrian / car
TURN = 'TURN'    # after the first pink line: turning left (TURN_ANGLE_DEG) while creeping forward
APPROACH = 'APPROACH'  # driving forward, searching for the pink line and lining up beside it
CENTRE = 'CENTRE'  # at the second pink line: turn on the spot until the pink line (bottom third of the line camera) is horizontal
FORWARD = 'FORWARD'  # centred on the pink line: drive straight for FORWARD_SEC
DONE = 'DONE'      # safety stop (centring timed out): stay stopped

# why we are stopped
PEDESTRIAN = 'pedestrian'   # red line at the crosswalk
LOOP = 'loop'               # timer ran out = at the loop entrance
PINK = 'pink'               # pink line seen in the desert after the loop
PINK_FINAL = 'pink_final'   # pink line reached after the turn

# all times below are sim seconds
STOP_SETTLE_SEC = 1.0        # how long to stay in STOP before starting to WAIT
WAIT_TIMEOUT_SEC = 20.0      # pedestrian wait only: go anyway if the pedestrian never exits (use None to disable this feature)
BOOST_SEC = 2.0              # how long to drive faster after the pedestrian wait is over
BOOST_FACTOR = 2.0           # forward speed multiplier during the boost 
LOOP_STOP_AFTER_SEC = 30.0   # seconds after the crosswalk wait ends until we stop at the loop
LOOP_WAIT_TIMEOUT_SEC = None  # loop wait only: go anyway after this long (None to disable this feature)
LOOP_FOLLOW_LEFT_SEC = 15.0  # after the car passes, hug the LEFT line this long: in, around and out of the loop (switches to hsv line detection after)
LOOP_SPEED_FACTOR = 1.5   # forward speed multiplier while hugging the left line
LEFT_TARGET_FRAC = 0.25      # where the left line should sit in the line camera image, 0 is left, 1 is right
LOOP_KP = 10.0   # kp while hugging the left line
PINK_ARM_DELAY_SEC = 15.0    # pink detection only starts this long after the loop is exited (prevents seeing the pink line out of the loop)

# After the first pink stop: turn left TURN_ANGLE_DEG degrees, then search for the next pink line, line up beside it and stop
TURN_ANGLE_DEG = 65.0        # how far to turn left 
TURN_ANGULAR_SPEED = 1.0     # rad/s while turning left
TURN_LINEAR_SPEED = 0.5      # forward speed while turning, so it moves forward as it turns
TURN_SEC = np.radians(TURN_ANGLE_DEG) / TURN_ANGULAR_SPEED   # sim seconds for the turn
SEARCH_SPEED = 1.3           # forward speed while no pink is visible (it has to climb the mountain)
APPROACH_SPEED = 1.3         # forward speed while lining up with the pink line
APPROACH_KP = 10.0            # steering gain for lining up
PINK_TARGET_FRAC = 0.35      # where the pink should sit across the image when searching (lower is left, higher is right)
PINK_IGNORE_AFTER_TURN_SEC = 3.0  # after the turn, drive straight and ignore pink this long (so we don't re-find the line we stopped at)
PINK_SEEN_MIN_PIXELS = 200   # amount of pink detected needed to start lining up with it
PINK_FINAL_MIN_PIXELS = 6000 # this much pink in the line camera (for stopping mechanism)
APPROACH_TIMEOUT_SEC = 30.0  # safety: stop if the line was never reached after this long (None to disable)

# at the second pink line, it turns on the spot until the pink line is horizontal in the frame, then drive forward
CENTRE_SPEED = 0.0           # forward speed while centring (0 is rotating on the spot)
CENTRE_KP = 3.0              # steering gain for centring on the pink line
CENTRE_MIN_PIXELS = 300      # this much pink in the bottom third of the line camera = the pink line is visible
CENTRE_TARGET_FRAC = 0.5     # used for the green target line drawn on the debug image
CENTRE_TOLERANCE = 0.03      # |pink angle error| in radians below this counts as centred (0 is perfectly horizontal)
CENTRE_HOLD_FRAMES = 40      # must stay centred this many line camera frames in a row before stopping
CENTRE_MAX_SEC = 15.0        # safety: stop after this long whatever happens
FORWARD_SPEED = 0.8          # straight forward speed after centring
FORWARD_SEC = 10.0            # how long to drive straight before HSV line following resumes

# line following speed and steering (FINAL means it's after the second pink line)
FINAL_BASE_SPEED = 1.0       # forward speed when centred on the lane, after the second pink line
FINAL_KP = 10.0              # steering gain after the second pink line
BASE_SPEED = 0.5             # forward speed when the robot is centred on the lane
MIN_SPEED = 0.05             # slowest forward speed, used when the error is large
SPEED_DROP_FRAC = 1.0        # how much of BASE_SPEED is lost at full error 
KP = 5.0                     # steering gain (regular)

# clueboard photos
CLUE_PHOTOS_PER_BOARD = 9    # photos taken of each clueboard
CLUE_PHOTO_EVERY = 2         # take one photo every this many camera frames while the blue border is in view
CLUE_PHOTO_STATES = (GO, TURN, APPROACH, CENTRE, FORWARD)  # states where photos are taken (add STOP, WAIT, DONE to also take them while stopped)

# neural network that reads the clueboard letters
MODEL_PATH = "/home/fizzer/Downloads/hjv2.keras"

# competition timer: start message is sent once at the beginning, stop message after the last clue is published
LAST_CLUE_ID = 8             # BANDIT: publishing this clue stops the timer
TIMER_START_TRIES = 5        # wait up to this many seconds for the scorer to subscribe, then send the start message anyway


class LineFollower(Node):
    def __init__(self):
        super().__init__('line_follower')

        self.bridge = CvBridge()

        # simulation time in seconds, updated from /clock. Every timer below uses this.
        self.sim_time = 0.0
        self.clock_received = False

        # true when there is red in the bottom half of the right third of the front camera view
        self.red_right = False

        # state machine 
        self.state = GO
        self.state_start = self.sim_time
        self.stop_reason = None         # PEDESTRIAN, LOOP, PINK or PINK_FINAL while in STOP/WAIT
        self.pedestrian_done = False    # red line is only checked until the crossing is done
        self.loop_done = False          # loop stop only happens once
        self.crossing_done_time = None  # when the pedestrian wait ended; the loop timer starts here
        self.boost_start = None         # set when leaving the pedestrian wait; boost lasts BOOST_SEC
        self.tracker = PedestrianTracker()
        self.car_tracker = CarPassTracker()
        self.left_follow_start = None   # set when the car has passed; left-hugging lasts LOOP_FOLLOW_LEFT_SEC
        self.desert_mode = False        # True once the left-hugging window is over: HSV line detection
        self.desert_start_time = None   # when the loop was exited; the pink-detection delay starts here
        self.pink_done = False          # pink stop only happens once
        self.approach_cmd = (0.0, 0.0)  # (linear, angular) set by callback1 while in APPROACH
        self.final_follow = False       # True from the second pink line on: HSV line following at FINAL_BASE_SPEED / FINAL_KP
        self.centre_frames = 0          # consecutive line camera frames with the pink line centred

        # clueboard photo takers (back left & back right cameras). Photos are saved to left and right
        self.clue_photos_left = PhotoTaker(
            n=CLUE_PHOTOS_PER_BOARD,
            every=CLUE_PHOTO_EVERY,
            save_dir=os.path.expanduser("~/clue_photos/back_left"),
        )
        self.clue_photos_right = PhotoTaker(
            n=CLUE_PHOTOS_PER_BOARD,
            every=CLUE_PHOTO_EVERY,
            save_dir=os.path.expanduser("~/clue_photos/back_right"),
        )
        self.latest_clue_photos = []    #for NN
        self.get_logger().info(
            f'Clue photos will be saved to {self.clue_photos_left.save_dir} and {self.clue_photos_right.save_dir}'
        )

        #clueboard reader (neural network) and the /score_tracker publisher
        self.score_publisher = ClueClassifier(MODEL_PATH)
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.clue_executor = ThreadPoolExecutor(max_workers=1)

        # competition timer (start message sent once, shortly after the node starts; stop message sent once)
        self.timer_started = False
        self.timer_stopped = False
        self.start_attempts = 0
        self.start_timer_handle = self.create_timer(1.0, self.start_timer_once)

        # simulation clock subscription
        self.clock_sub = self.create_subscription(Clock, '/clock', self.clock_callback, 10)

        # camera image subscription
        self.image_sub = self.create_subscription(Image,'/line_camera/image_raw', self.callback1, 1)
        self.front_sub = self.create_subscription(Image,'/camera/image_raw', self.front_callback, 1)
        self.back_left_sub = self.create_subscription(
            Image, '/back_left_camera/image_raw', self.back_left_callback, 1
        )
        self.back_right_sub = self.create_subscription(
            Image, '/back_right_camera/image_raw', self.back_right_callback, 1
        )

        # velocity command publisher
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)

        # processed camera image publishers
        self.gray_pub = self.create_publisher(Image, '/line_camera/grayscale', 1)
        self.threshold_pub = self.create_publisher(Image, '/line_camera/threshold', 1)
        self.debugimage_pub = self.create_publisher(Image, '/line_camera/debugimage', 1)

        # pedestrian detection views (front camera)
        self.ped_mask_pub = self.create_publisher(Image, '/camera/pedestrian_mask', 1)
        self.ped_debug_pub = self.create_publisher(Image, '/camera/pedestrian_debug', 1)

        # car motion detection view (front camera, only published while waiting at the loop)
        self.car_debug_pub = self.create_publisher(Image, '/camera/car_motion_debug', 1)

        self.get_logger().info('Line follower node started. Waiting for /clock...')

    def clock_callback(self, msg):
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9
        if not self.clock_received:
            self.clock_received = True
            self.get_logger().info('First /clock message received.')

    def region_of_interest(self, frame, vertices):
        """Keep only the lower trapezoidal/rectangular area of the image."""
        y_start = vertices[0][1]
        roi = np.zeros_like(frame)
        roi[y_start:, :] = frame[y_start:, :]
        return roi

    def publish_stop(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist)

    def send_score_text(self, text):
        msg = String()
        msg.data = text
        self.score_pub.publish(msg)
        self.get_logger().info(f'Published to /score_tracker: "{text}"')

    def start_timer_once(self):
        # clue ID 0 starts the competition timer. Sent once; a message sent before the scorer has
        # subscribed can be lost, so wait for a subscriber (give up waiting after TIMER_START_TRIES)
        if self.timer_started:
            return
        self.start_attempts += 1
        if self.score_pub.get_subscription_count() == 0 and self.start_attempts < TIMER_START_TRIES:
            return
        self.send_score_text(timer_message(START_ID))
        self.timer_started = True
        self.start_timer_handle.cancel()

    def stop_timer_once(self):
        # clue ID -1 stops the competition timer. Sent once, safe to call from anywhere
        if self.timer_stopped:
            return
        self.send_score_text(timer_message(STOP_ID))
        self.timer_stopped = True

    def set_state(self, new_state):
        self.get_logger().info(f'State: {self.state} -> {new_state}')
        self.state = new_state
        self.state_start = self.sim_time

    def seconds_in_state(self):
        return self.sim_time - self.state_start

    def start_stop(self, reason):
        self.stop_reason = reason
        self.get_logger().info(f'Stopping for: {reason}')
        self.set_state(STOP)

    def _process_clue_camera(self, msg, taker, camera_name):
        if self.state not in CLUE_PHOTO_STATES:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        photos = taker.update(bgr)
        if photos:
            self.latest_clue_photos = photos
            self.get_logger().info(
                f'Captured {len(photos)} photos of clueboard {taker.board_id - 1} ({camera_name})'
            )
            # read the board on a worker thread so the camera callbacks aren't blocked
            self.clue_executor.submit(self._classify_and_publish, list(photos))

    def _classify_and_publish(self, photos):
        try:
            text = self.score_publisher.read_board(photos)
        except Exception as e:
            self.get_logger().error(f'Clue reading failed: {e}')
            return
        if text is None:
            self.get_logger().info(self.score_publisher.last_status)
            return
        msg = String()
        msg.data = text
        self.score_pub.publish(msg)
        self.get_logger().info(f'Published to /score_tracker: "{text}" ({self.score_publisher.last_status})')

        # last clue published: stop the competition timer (after the clue message, so order is kept)
        if self.score_publisher.last_clue_id == LAST_CLUE_ID:
            self.stop_timer_once()

    def back_left_callback(self, msg):
        self._process_clue_camera(msg, self.clue_photos_left, 'back_left')

    def back_right_callback(self, msg):
        self._process_clue_camera(msg, self.clue_photos_right, 'back_right')

    def front_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        self.red_right = detect_red_in_right_third(frame)

        # pedestrian detection runs every frame so you can always see it in the debug views
        ped_mask = blue_mask(frame)
        ped_det = find_pedestrian(ped_mask)
        ped_debug = draw_debug(frame, ped_mask, ped_det,
                               label=f'{self.state}  seen:{self.tracker.seen}  missing:{self.tracker.missing}/{self.tracker.missing_frames}')
        self.ped_mask_pub.publish(self.bridge.cv2_to_imgmsg(ped_mask, encoding='mono8'))
        self.ped_debug_pub.publish(self.bridge.cv2_to_imgmsg(ped_debug, encoding='rgb8'))

        if self.state == GO:
            if not self.pedestrian_done:
                # stage 1: red line to pedestrian crossing
                if self.red_right:
                    self.start_stop(PEDESTRIAN)
            elif not self.loop_done:
                # stage 2: stop once LOOP_STOP_AFTER_SEC has passed since the crossing wait ended
                since_crossing = self.sim_time - self.crossing_done_time
                if since_crossing >= LOOP_STOP_AFTER_SEC:
                    self.start_stop(LOOP)

        elif self.state == STOP:
            if self.seconds_in_state() >= STOP_SETTLE_SEC:
                self.tracker.reset()
                self.car_tracker.reset()   
                self.set_state(WAIT)

        elif self.state == WAIT:
            if self.stop_reason == PEDESTRIAN:
                exit_side = self.tracker.update(ped_det, frame.shape[1])
                if exit_side is not None:
                    self.get_logger().info(f'Pedestrian left the frame to the {exit_side}.')
                    self.leave_wait()
                elif WAIT_TIMEOUT_SEC is not None and self.seconds_in_state() >= WAIT_TIMEOUT_SEC:
                    self.get_logger().warn('Wait timeout reached, going anyway.')
                    self.leave_wait()
            elif self.stop_reason == LOOP:
                # camera is still, so frame differencing sees only the car
                passed, motion, box = self.car_tracker.update(frame)
                self.car_debug_pub.publish(self.bridge.cv2_to_imgmsg(
                    self.car_tracker.draw_debug(frame, motion, box, 'waiting for car'),
                    encoding='rgb8'))
                if passed:
                    self.get_logger().info('Car has passed, going into the loop.')
                    self.leave_wait()
                elif LOOP_WAIT_TIMEOUT_SEC is not None and self.seconds_in_state() >= LOOP_WAIT_TIMEOUT_SEC:
                    self.get_logger().warn('Loop wait timeout reached, going anyway.')
                    self.leave_wait()
            elif self.stop_reason == PINK:
                # stopped at the first pink line: turn left TURN_ANGLE_DEG degrees, then search for the next one
                self.set_state(TURN)
            elif self.stop_reason == PINK_FINAL:
                # reached the second pink line: turn on the spot until it is centred
                self.stop_reason = None
                self.final_follow = True
                self.centre_frames = 0
                self.set_state(CENTRE)

    def leave_wait(self):
        if self.stop_reason == PEDESTRIAN:
            self.pedestrian_done = True
            self.crossing_done_time = self.sim_time
            self.boost_start = self.sim_time
        elif self.stop_reason == LOOP:
            self.loop_done = True
            self.left_follow_start = self.sim_time
        self.stop_reason = None
        self.set_state(GO)

    def boost_active(self):
        if self.boost_start is None:
            return False
        if self.sim_time - self.boost_start >= BOOST_SEC:
            self.boost_start = None
            return False
        return True

    def follow_left_active(self):
        if self.left_follow_start is None:
            return False
        if self.sim_time - self.left_follow_start >= LOOP_FOLLOW_LEFT_SEC:
            self.left_follow_start = None
            self.desert_mode = True
            self.desert_start_time = self.sim_time
            self.get_logger().info('Left-hugging done, switching to desert (HSV) line detection.')
            return False
        return True

    def callback1(self, msg):
        # convert the ROS Image message to an OpenCV image
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')

        height, width = frame.shape[:2]

        vertices = [
            (0, int(height * (2 / 3))),
            (width, int(height * (2 / 3))),
            (width, height),
            (0, height)
        ]

        # checked first because it flips desert_mode on the frame the left-hugging window ends
        loop_mode = self.follow_left_active()

        # stage 3 (line camera): PINK_ARM_DELAY_SEC after exiting the loop, stop when pink shows up
        # on the left. Done before the steering so the stop takes effect on this exact frame.
        if (self.state == GO and self.pedestrian_done and self.loop_done and not self.pink_done
                and self.desert_start_time is not None
                and self.sim_time - self.desert_start_time >= PINK_ARM_DELAY_SEC
                and detect_pink_in_frame(frame)):
            self.pink_done = True
            self.start_stop(PINK)

        # TURN to APPROACH (line camera), it's timed left turn, then drive forward searching for
        # the pink line, line up beside it, and stop once there is enough pink in the frame
        if self.state == TURN:
            if self.seconds_in_state() >= TURN_SEC:
                self.approach_cmd = (SEARCH_SPEED, 0.0)
                self.set_state(APPROACH)
        elif self.state == APPROACH:
            if self.seconds_in_state() < PINK_IGNORE_AFTER_TURN_SEC:
                # still close to the pink line we stopped at: drive straight and ignore pink
                self.approach_cmd = (SEARCH_SPEED, 0.0)
            elif detect_pink_in_frame(frame, PINK_FINAL_MIN_PIXELS):
                self.start_stop(PINK_FINAL)
            elif APPROACH_TIMEOUT_SEC is not None and self.seconds_in_state() >= APPROACH_TIMEOUT_SEC:
                self.get_logger().warn('Approach timeout reached, stopping.')
                self.start_stop(PINK_FINAL)
            else:
                count, pink_cx = pink_stats(frame, PINK_SEEN_MIN_PIXELS)
                if pink_cx is None:
                    self.approach_cmd = (SEARCH_SPEED, 0.0)          
                else:
                    # keep the pink at PINK_TARGET_FRAC across the image. Below 0.5 that puts the pink on the left
                    error = (pink_cx - PINK_TARGET_FRAC * width) / (width / 2.0)  
                    self.approach_cmd = (APPROACH_SPEED, -APPROACH_KP * error)

        # CENTRE (line camera), look for the pink line in the bottom third only and measure its angle
        # (0 is horizontal in the frame). The robot turns on the spot until the line is horizontal.
        pink_visible = False
        pink_error = 0.0
        pink_px = None
        if self.state == CENTRE:
            if self.seconds_in_state() >= CENTRE_MAX_SEC:
                self.get_logger().warn('Centring timeout reached, stopping.')
                self.set_state(DONE)
            else:
                theta, pink_cx = pink_angle(frame, CENTRE_MIN_PIXELS)
                if theta is not None:
                    pink_visible = True
                    pink_px = pink_cx
                    pink_error = theta  
                    if abs(pink_error) <= CENTRE_TOLERANCE:
                        self.centre_frames += 1
                    else:
                        self.centre_frames = 0
                    if self.centre_frames >= CENTRE_HOLD_FRAMES:
                        self.get_logger().info('Centred on the pink line, driving forward.')
                        pink_visible = False
                        self.set_state(FORWARD)
                else:
                    self.centre_frames = 0

        # FORWARD (line camera frames), drive straight for FORWARD_SEC, then HSV line following at FINAL speed / gain
        if self.state == FORWARD and self.seconds_in_state() >= FORWARD_SEC:
            self.get_logger().info('Forward drive done, back to HSV line following.')
            self.final_follow = True
            self.set_state(GO)

        roi = self.region_of_interest(frame, vertices)
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        if self.desert_mode:
            # after the loop: faint pale lines on grass, use HSV mask
            reversethreshold = line_mask(roi)
        else:
            # road: bright white lines on dark gray use grayscale threshold
            _, threshold = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            reversethreshold = cv2.bitwise_not(threshold)

        # publish the grayscale and thresholded images
        self.gray_pub.publish(self.bridge.cv2_to_imgmsg(gray, encoding='mono8'))
        self.threshold_pub.publish(self.bridge.cv2_to_imgmsg(reversethreshold, encoding='mono8'))

        twist = Twist()
        debug = frame.copy()

        # always show the state; while centring also show the angle error and how long it has been centred
        label = self.state
        if self.state in (CENTRE, DONE):
            label += f'  pink err:{pink_error:+.2f}  held:{self.centre_frames}/{CENTRE_HOLD_FRAMES}'
        cv2.putText(debug, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if self.state == CENTRE:
            cv2.line(debug, (int(CENTRE_TARGET_FRAC * width), vertices[0][1]),
                     (int(CENTRE_TARGET_FRAC * width), height), (0, 255, 0), 1)
            if pink_px is not None:
                cv2.circle(debug, (int(pink_px), (vertices[0][1] + height) // 2), 8, (255, 255, 0), -1)

        mid = width // 2
        left_m = cv2.moments(reversethreshold[:, :mid], binaryImage=True)
        right_m = cv2.moments(reversethreshold[:, mid:], binaryImage=True)

        dot_y = (vertices[0][1] + height) // 2

        if loop_mode:
            # loop mode: ignore the right line and keep the LEFT line at a fixed spot
            target_x = LEFT_TARGET_FRAC * width
            cv2.line(debug, (int(target_x), vertices[0][1]), (int(target_x), height), (0, 255, 0), 1)
            if left_m['m00'] > 0:
                left_cx = left_m['m10'] / left_m['m00']
                cv2.circle(debug, (int(left_cx), dot_y), 6, (255, 255, 0), -1)
                norm_error = (left_cx - target_x) / (width / 2.0)
                twist.linear.x = LOOP_SPEED_FACTOR * max(MIN_SPEED, BASE_SPEED - SPEED_DROP_FRAC * BASE_SPEED * abs(norm_error))
                twist.angular.z = -LOOP_KP * norm_error
            else:
                # left line lost, keep going left (basically going in a circle)
                twist.linear.x = 0.1
                twist.angular.z = 2
        elif left_m['m00'] > 0 and right_m['m00'] > 0:
            left_cx = left_m['m10'] / left_m['m00']
            right_cx = mid + right_m['m10'] / right_m['m00']
            cx = int((left_cx + right_cx) / 2)

            # DEBUGGING, yellow dots on each line, red dot on the lane centre
            cv2.circle(debug, (int(left_cx), dot_y), 6, (255, 255, 0), -1)
            cv2.circle(debug, (int(right_cx), dot_y), 6, (255, 255, 0), -1)
            cv2.circle(debug, (cx, dot_y), 8, (255, 0, 0), -1)

            norm_error = (cx - width / 2.0) / (width / 2.0)
            base_speed = FINAL_BASE_SPEED if self.final_follow else BASE_SPEED
            kp = FINAL_KP if self.final_follow else KP
            twist.linear.x = max(MIN_SPEED, base_speed - SPEED_DROP_FRAC * base_speed * abs(norm_error))
            twist.angular.z = -kp * norm_error
        elif left_m['m00'] > 0:
            # only the left line visible, turn a little right
            twist.linear.x = 0.1
            twist.angular.z = -2

        elif right_m['m00'] > 0:
            # only the right line visible, turn a little left
            twist.linear.x = 0.1
            twist.angular.z = 2

        else:
            # no lines visible, stop
            twist.linear.x = 0.0
            twist.angular.z = 0.0

        self.debugimage_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding='rgb8'))
        twist.linear.x = float(twist.linear.x)
        twist.angular.z = float(twist.angular.z)

        # TURN, turn left while moving forward a little. APPROACH: use the command from the pink search/alignment above.
        # CENTRE, turn on the spot toward the pink line (or hold still if it isn't visible).
        # FORWARD, straight ahead at FORWARD_SPEED.
        # STOP, WAIT and DONE, hold still. GO: use the line-following command above.
        if self.state == TURN:
            twist.linear.x = TURN_LINEAR_SPEED
            twist.angular.z = TURN_ANGULAR_SPEED
        elif self.state == APPROACH:
            twist.linear.x = float(self.approach_cmd[0])
            twist.angular.z = float(self.approach_cmd[1])
        elif self.state == CENTRE:
            if pink_visible:
                # positive angle error (right end lower) is turn right 
                twist.linear.x = CENTRE_SPEED
                twist.angular.z = -CENTRE_KP * pink_error
            else:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
        elif self.state == FORWARD:
            twist.linear.x = FORWARD_SPEED
            twist.angular.z = 0.0
        elif self.state != GO:
            twist.linear.x = 0.0
            twist.angular.z = 0.0
        elif self.boost_active():
            # drive faster for BOOST_SEC after the pedestrian wait, then fall back to normal speed
            twist.linear.x *= BOOST_FACTOR

        self.cmd_vel_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()