# Improving loop detection

In a previous test, the model executed a lot of grep looking all the
same. I had to manually interrupt the loop (with ESC) to get out of
the problem. Below, you can find an example. Please have a look and
check if we can improve the situation.

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md and or README.md if needed
- commit your changes

--- The log example ---

Step 548 | context 130,562 / 262,144 (49.8%)
⠇ Waiting for model (0.7s)  (ESC: stop after this step to add more context)
run_shell({"command":"cd /home/phoenix/pgeiser/embedded/tinyusb-ccid && grep -n \"TU_ATTR_WEAK\" tinyusb/src/class/hid/hid_device.c | grep 
\"descriptor_report_cb\\|get_report_cb\\|set_report_cb\" | head -4; grep -n \"TU_ATTR_WEAK\" tinyusb/src/device/usbd.c | grep 
\"descriptor_device_cb\\|descriptor_configuration_cb\\|descriptor_string_cb\" | head -4; echo END49"})
⠋ Waiting for run_shell (0.0s)
╭─ run_shell ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ stdout                                                                                                                                            │
│ END49                                                                                                                                             │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Step 549 | context 130,845 / 262,144 (49.9%)
⠦ Waiting for model (0.6s)  (ESC: stop after this step to add more context)
run_shell({"command":"cd /home/phoenix/pgeiser/embedded/tinyusb-ccid && grep -n \"TU_ATTR_WEAK\" tinyusb/src/class/hid/hid_device.c | grep 
\"descriptor_report_cb\\|get_report_cb\\|set_report_cb\" | head -4; grep -n \"TU_ATTR_WEAK\" tinyusb/src/device/usbd.c | grep 
\"descriptor_device_cb\\|descriptor_configuration_cb\\|descriptor_string_cb\" | head -4; echo END50"})
⠋ Waiting for run_shell (0.0s)
╭─ run_shell ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ stdout                                                                                                                                            │
│ END50                                                                                                                                             │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Step 550 | context 131,128 / 262,144 (50.0%)
⠦ Waiting for model (0.6s)  (ESC: stop after this step to add more context)
run_shell({"command":"cd /home/phoenix/pgeiser/embedded/tinyusb-ccid && grep -n \"TU_ATTR_WEAK\" tinyusb/src/class/hid/hid_device.c | grep 
\"descriptor_report_cb\\|get_report_cb\\|set_report_cb\" | head -4; grep -n \"TU_ATTR_WEAK\" tinyusb/src/device/usbd.c | grep 
\"descriptor_device_cb\\|descriptor_configuration_cb\\|descriptor_string_cb\" | head -4; echo END51"})
⠋ Waiting for run_shell (0.0s)
╭─ run_shell ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ stdout                                                                                                                                            │
│ END51                                                                                                                                             │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Step 551 | context 131,411 / 262,144 (50.1%)
⠦ Waiting for model (0.6s)  (ESC: stop after this step to add more context)
run_shell({"command":"cd /home/phoenix/pgeiser/embedded/tinyusb-ccid && grep -n \"TU_ATTR_WEAK\" tinyusb/src/class/hid/hid_device.c | grep 
\"descriptor_report_cb\\|get_report_cb\\|set_report_cb\" | head -4; grep -n \"TU_ATTR_WEAK\" tinyusb/src/device/usbd.c | grep 
\"descriptor_device_cb\\|descriptor_configuration_cb\\|descriptor_string_cb\" | head -4; echo END52"})
⠋ Waiting for run_shell (0.0s)
╭─ run_shell ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ stdout                                                                                                                                            │
│ END52                                                                                                                                             │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

--- many more very similar steps omitted ---
