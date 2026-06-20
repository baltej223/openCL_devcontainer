run:
# 	gcc main.c -lOpenCL -o main && ./main
	gcc main.c -O3 -lOpenCL -lm -o burn && ./burn

test-it:
	gcc test.c -lOpenCL -o test && ./test 