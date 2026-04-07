from inspection.agent import main

if __name__ == "__main__":
    main()


#python3 jetson_agent.py --api-base http://192.168.31.148:5000 --sensor-id 0 --width 960 --height 540 --fr 30 --send-image --focus 400


# or equivalently:
#python3 -m inspection.agent --api-base http://192.168.x.x:5000 --focus 400