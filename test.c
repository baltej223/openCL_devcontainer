#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

#define WIDTH 10000
#define HEIGHT 10000
#define MAX_ITER 10000

const char *kernel_source =
"__kernel void mandelbrot("
"    __global int* output,"
"    int width,"
"    int height,"
"    float zoom,"
"    float offset_x,"
"    float offset_y,"
"    int max_iter)"
"{"
"    int gid = get_global_id(0);"
"    int x = gid % width;"
"    int y = gid / width;"
"    if (x >= width || y >= height) return;"

"    float real = ((float)x - width * 0.5f) / zoom + offset_x;"
"    float imag = ((float)y - height * 0.5f) / zoom + offset_y;"

"    float zr = 0.0f;"
"    float zi = 0.0f;"
"    int iter = 0;"

"    while ((zr * zr + zi * zi <= 4.0f) && (iter < max_iter))"
"    {"
"        float zr_new = zr * zr - zi * zi + real;"
"        zi = 2.0f * zr * zi + imag;"
"        zr = zr_new;"
"        iter++;"
"    }"

"    output[gid] = iter;"
"}";

int main() {
cl_int err;

cl_platform_id platform;
cl_device_id device;

err = clGetPlatformIDs(1, &platform, NULL);
if (err != CL_SUCCESS) {
    printf("Failed to get platform: %d\n", err);
    return 1;
}

err = clGetDeviceIDs(
    platform,
    CL_DEVICE_TYPE_GPU,
    1,
    &device,
    NULL
);

if (err != CL_SUCCESS) {
    printf("Failed to get GPU: %d\n", err);
    return 1;
}

char gpu_name[256];

clGetDeviceInfo(
    device,
    CL_DEVICE_NAME,
    sizeof(gpu_name),
    gpu_name,
    NULL
);

printf("Using GPU: %s\n", gpu_name);

cl_context context =
    clCreateContext(
        NULL,
        1,
        &device,
        NULL,
        NULL,
        &err
    );

cl_command_queue queue =
    clCreateCommandQueue(
        context,
        device,
        0,
        &err
    );

cl_program program =
    clCreateProgramWithSource(
        context,
        1,
        &kernel_source,
        NULL,
        &err
    );

err = clBuildProgram(
    program,
    1,
    &device,
    NULL,
    NULL,
    NULL
);

if (err != CL_SUCCESS) {
    size_t log_size;

    clGetProgramBuildInfo(
        program,
        device,
        CL_PROGRAM_BUILD_LOG,
        0,
        NULL,
        &log_size
    );

    char *log = malloc(log_size);

    clGetProgramBuildInfo(
        program,
        device,
        CL_PROGRAM_BUILD_LOG,
        log_size,
        log,
        NULL
    );

    printf("Build Error:\n%s\n", log);

    free(log);
    return 1;
}

cl_kernel kernel =
    clCreateKernel(
        program,
        "mandelbrot",
        &err
    );

int *pixels =
    malloc(sizeof(int) * WIDTH * HEIGHT);

cl_mem output =
    clCreateBuffer(
        context,
        CL_MEM_WRITE_ONLY,
        sizeof(int) * WIDTH * HEIGHT,
        NULL,
        &err
    );

float zoom = 500.0f;
float offset_x = -0.75f;
float offset_y = 0.0f;
int max_iter = MAX_ITER;

clSetKernelArg(kernel, 0, sizeof(cl_mem), &output);
clSetKernelArg(kernel, 1, sizeof(int), &((int){WIDTH}));
clSetKernelArg(kernel, 2, sizeof(int), &((int){HEIGHT}));
clSetKernelArg(kernel, 3, sizeof(float), &zoom);
clSetKernelArg(kernel, 4, sizeof(float), &offset_x);
clSetKernelArg(kernel, 5, sizeof(float), &offset_y);
clSetKernelArg(kernel, 6, sizeof(int), &max_iter);

size_t global_size = WIDTH * HEIGHT;

printf("Launching %zu GPU threads...\n", global_size);

err = clEnqueueNDRangeKernel(
    queue,
    kernel,
    1,
    NULL,
    &global_size,
    NULL,
    0,
    NULL,
    NULL
);

if (err != CL_SUCCESS) {
    printf("Kernel launch failed: %d\n", err);
    return 1;
}

clFinish(queue);

clEnqueueReadBuffer(
    queue,
    output,
    CL_TRUE,
    0,
    sizeof(int) * WIDTH * HEIGHT,
    pixels,
    0,
    NULL,
    NULL
);

FILE *f = fopen("mandelbrot.ppm", "w");

fprintf(f, "P3\n%d %d\n255\n", WIDTH, HEIGHT);

for (int i = 0; i < WIDTH * HEIGHT; i++) {
    int v = pixels[i];

    int r = (v * 9) % 256;
    int g = (v * 7) % 256;
    int b = (v * 5) % 256;

    if (v == MAX_ITER) {
        r = g = b = 0;
    }

    fprintf(f, "%d %d %d ", r, g, b);
}

fclose(f);

printf("Generated mandelbrot.ppm\n");

clReleaseMemObject(output);
clReleaseKernel(kernel);
clReleaseProgram(program);
clReleaseCommandQueue(queue);
clReleaseContext(context);

free(pixels);

return 0;

}
