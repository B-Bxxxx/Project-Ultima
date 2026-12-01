; Modular 5-Axis CAM Framework
; Profile: Klipper 5-Axis
;LAYER_COUNT:0
M83 ; Relative extrusion mode
G90 ; Absolute positioning

; Start G-Code
G90 ; Absolute XYZ
M83 ; Relative E
G28 ; Home all axes
G92 E0 ; Reset Extruder
; -------------------
; -------------------
; End G-Code
G0 Z30.000 F3000
G0 B0 C0 F3000
M104 S0 ; Turn off extruder
M140 S0 ; Turn off bed
M84 ; Disable motors
