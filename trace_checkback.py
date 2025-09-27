import sys
import logging

# Set up logging
logging.basicConfig(filename='trace.log', level=logging.INFO)

def trace_calls(frame, event, arg):
    if event == 'call':
        code = frame.f_code
        logging.info(f"Calling {code.co_name} at {code.co_filename}:{frame.f_lineno}")
    elif event == 'line':
        logging.info(f"Executing line {frame.f_lineno} in {frame.f_code.co_name}")
    elif event == 'return':
        logging.info(f"{frame.f_code.co_name} returned {arg}")
    return trace_calls

sys.settrace(trace_calls)

# Example function
def foo():
    print("Inside foo")

foo()
