import threading
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.exceptions import ROSInterruptException
import signal
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from math import sin, cos

class Robot(Node):
    def __init__(self):
        super().__init__('robot')

        self.bridge = CvBridge()
        self.subscription = self.create_subscription(Image, "camera/image_raw", self.callback, 10)
        self.sensitivity = 10
        self.action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.rate = self.create_rate(10)
        self.goal_list = [
            # outside the spawn room
            (-1.3, -4.6, 0),   
            # close to red box 
            (-10.9, 3.8, 0),    
            # close to green box
            (8.57, -12.8, 0), 
            # close to blue box
            (-8.86, -9.66, 0),  # close to blue box
        ]
        self.index = 0
        self.offset = 0
        self.goalreached = False
        self.goal_handle = None
        self.blue_box_detected = False
        self.has_logged_movement = False
        self.has_logged_1m = False
        self.Box_Height = 0
        self.send_goal_future = None
        self.blue_box_detection_counter = 0
        self.blue_box_detection_threshold = 30
        self.blue_box_min_area = 5000
        self.all_waypoints_visited = False

    def callback(self, data):
        image = self.bridge.imgmsg_to_cv2(data, 'bgr8')

        #colour ranges for each box
        min_green_range = np.array([50, 100, 100])
        max_green_range = np.array([60 + self.sensitivity, 255, 255])
        min_red_range = np.array([0, 100, 100])
        max_red_range = np.array([10, 255, 255])
        min_blue_range = np.array([110, 100, 100])
        max_blue_range = np.array([120 + self.sensitivity, 255, 255])

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        #colour masks
        mask_green = cv2.inRange(hsv, min_green_range, max_green_range)
        mask_red = cv2.inRange(hsv, min_red_range, max_red_range)
        mask_blue = cv2.inRange(hsv, min_blue_range, max_blue_range)

        #combine masks
        mask_all = cv2.bitwise_or(cv2.bitwise_or(mask_blue, mask_red), mask_green)
        res_brg = cv2.bitwise_and(image, image, mask=mask_all)

        #contours for each colour
        blue_box_contour, _ = cv2.findContours(mask_blue, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_SIMPLE)
        green_box_contour, _ = cv2.findContours(mask_green, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_SIMPLE)
        red_box_contour, _ = cv2.findContours(mask_red, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_SIMPLE)

        if len(blue_box_contour) > 0:
            blue_box_c = max(blue_box_contour, key=cv2.contourArea)
            #horizontal offset from image
            M = cv2.moments(blue_box_c)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                self.offset = cx - image.shape[1] // 2

            if cv2.contourArea(blue_box_c) > self.blue_box_min_area:
                self.blue_box_detection_counter += 1
                x, y, w, h = cv2.boundingRect(blue_box_c)
                cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 0), 2)
                #Estimates distance from box
                self.Box_Height = h

                if self.blue_box_detection_counter >= self.blue_box_detection_threshold:
                    if self.all_waypoints_visited:
                        self.blue_box_detected = True
                        if self.goal_handle is not None:
                            try:
                                self.goal_handle.cancel_goal_async()
                                self.goal_handle = None
                            except Exception as e:
                                self.get_logger().warn(f"Goal cancel error: {e}")
            else:
                self.blue_box_detected = False
                self.blue_box_detection_counter = 0
        else:
            self.blue_box_detected = False
            self.blue_box_detection_counter = 0

        # circle around green box if spotted
        if len(green_box_contour) > 0:
            green_box_c = max(green_box_contour, key=cv2.contourArea)
            if cv2.contourArea(green_box_c) > 1000:
                (x, y), radius = cv2.minEnclosingCircle(green_box_c)
                cv2.circle(image, (int(x), int(y)), int(radius), (255, 255, 0), 1)

        # circle around red box if spotted
        if len(red_box_contour) > 0:
            red_box_c = max(red_box_contour, key=cv2.contourArea)
            if cv2.contourArea(red_box_c) > 1000:
                (x, y), radius = cv2.minEnclosingCircle(red_box_c)
                cv2.circle(image, (int(x), int(y)), int(radius), (255, 255, 0), 3)

        # robot cameras
        cv2.namedWindow('Object_Detection', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Filter_Image', cv2.WINDOW_NORMAL)
        cv2.imshow('Object_Detection', image)
        cv2.resizeWindow('Object_Detection', 320, 240)
        cv2.imshow('Filter_Image', res_brg)
        cv2.resizeWindow('Filter_Image', 320, 240)
        cv2.waitKey(3)

    def send_goal(self, index):
        #waypoint navigation logic
        x, y, yaw = self.goal_list[index]
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.orientation.z = sin(yaw / 2)
        goal_msg.pose.pose.orientation.w = cos(yaw / 2)
        self.goalreached = True
        self.action_client.wait_for_server()
        self.send_goal_future = self.action_client.send_goal_async(
            goal_msg, feedback_callback=self.feedback_callback
        )
        self.send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Goal rejected')
            self.goalreached = False
            return
        self.goal_handle = goal_handle
        self.get_logger().info('Goal accepted: moving to next location')
        self.get_result_future = goal_handle.get_result_async()
        self.get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        self.get_logger().info(f'Navigation result: {future.result().result}')
        self.goalreached = False
        self.goal_handle = None
        # indicates that all waypoints are visited
        if self.index == 0:
            self.all_waypoints_visited = True
            self.get_logger().info('All waypoints visited - now tracking blue box')

    def feedback_callback(self, feedback_msg):
        pass

    def approach_blue_box(self):
        #navigation to blue box logic
        desired_velocity = Twist()
        angular_z = -0.005 * self.offset
        angular_z = max(-0.5, min(0.5, angular_z))

        if self.Box_Height < 505:
            desired_velocity.linear.x = 0.2
        else:
            #stop within 1 meter
            desired_velocity.linear.x = 0.0
            if not self.has_logged_1m:
                print("The robot stopped within a radius of 1 meter from the centre of the blue box")
                self.has_logged_1m = True

        desired_velocity.angular.z = angular_z
        self.publisher.publish(desired_velocity)
        self.rate.sleep()

    def stop(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = 0.0
        desired_velocity.angular.z = 0.0
        self.publisher.publish(desired_velocity)

def main():

    def signal_handler(sig, frame):
        robot.stop()
        rclpy.shutdown()

    rclpy.init(args=None)
    robot = Robot()

    signal.signal(signal.SIGINT, signal_handler)
    thread = threading.Thread(target=rclpy.spin, args=(robot,), daemon=True)
    thread.start()

    try:
        while rclpy.ok():
            if not robot.blue_box_detected:
                # finish waypoints until blue box is confirmed
                if not robot.goalreached:
                    robot.send_goal(robot.index)
                    robot.index = (robot.index + 1) % len(robot.goal_list)
            else:
                #approach blue box within 1 m when confirmed
                if robot.Box_Height >= 505:
                    robot.stop()
                    if not robot.has_logged_1m:
                        print("The robot stopped within a radius of 1 meter from the centre of the blue box")
                        robot.has_logged_1m = True
                else:
                    if not robot.has_logged_movement:
                        print("Approaching and centering on blue box...")
                        robot.has_logged_movement = True
                    robot.approach_blue_box()
            time.sleep(0.1)
    except ROSInterruptException:
        pass

    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()