#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// #define THREADS 500000
#define THREADS 1000000

const char *kernel_source =
"__kernel void burn(__global float *out)"
"{"
"    uint gid = get_global_id(0);"

"    float x = (float)gid;"
"    float y = x * 0.1234567f;"

"    for(uint i = 0; i < 100000; i++)"
"    {"
"        x = sin(x) + cos(y);"
"        y = sqrt(fabs(x * y) + 1.0f);"
"        x = x * 1.0000001f + y;"
"    }"

"    out[gid] = x;"
"}";

int main() {
    cl_int err;

    cl_platform_id platform;
    cl_device_id device;

    err = clGetPlatformIDs(1, &platform, NULL);
    if (err != CL_SUCCESS) {
        printf("Failed to get platform\n");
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
        printf("Failed to get GPU\n");
        return 1;
    }

    char name[256];

    clGetDeviceInfo(
        device,
        CL_DEVICE_NAME,
        sizeof(name),
        name,
        NULL
    );

    printf("GPU: %s\n", name);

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

        printf("%s\n", log);
        free(log);

        return 1;
    }

    cl_kernel kernel =
        clCreateKernel(
            program,
            "burn",
            &err
        );

    cl_mem output =
        clCreateBuffer(
            context,
            CL_MEM_WRITE_ONLY,
            sizeof(float) * THREADS,
            NULL,
            &err
        );

    clSetKernelArg(
        kernel,
        0,
        sizeof(cl_mem),
        &output
    );

    size_t global_size = THREADS;

    printf("Launching %d GPU threads...\n", THREADS);

    clock_t start = clock();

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

    clFinish(queue);

    clock_t end = clock();

    printf(
        "Kernel time: %.2f sec\n",
        (double)(end - start) / CLOCKS_PER_SEC
    );

    float *results =
        malloc(sizeof(float) * THREADS);

    clEnqueueReadBuffer(
        queue,
        output,
        CL_TRUE,
        0,
        sizeof(float) * THREADS,
        results,
        0,
        NULL,
        NULL
    );

    printf("Result[0] = %f\n", results[0]);
    printf("Result[last] = %f\n", results[THREADS - 1]);

    free(results);

    clReleaseMemObject(output);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}