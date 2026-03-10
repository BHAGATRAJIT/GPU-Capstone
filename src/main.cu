#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "../lib/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../lib/stb_image_write.h"

#define BLOCK 16

__global__ void grayscale(unsigned char* rgb, unsigned char* gray, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < w && y < h)
    {
        int idx = (y*w + x) * 3;

        float r = rgb[idx];
        float g = rgb[idx+1];
        float b = rgb[idx+2];

        gray[y*w+x] = 0.299f*r + 0.587f*g + 0.114f*b;
    }
}

__global__ void threshold(unsigned char* in, unsigned char* out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < w && y < h)
    {
        int idx = y*w+x;
        out[idx] = (in[idx] > 128) ? 255 : 0;
    }
}

__global__ void blur(unsigned char* in, unsigned char* out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x>0 && x<w-1 && y>0 && y<h-1)
    {
        int sum = 0;

        for(int dy=-1;dy<=1;dy++)
        for(int dx=-1;dx<=1;dx++)
        sum += in[(y+dy)*w+(x+dx)];

        out[y*w+x] = sum/9;
    }
}

__global__ void sobel(unsigned char* in, unsigned char* out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x>0 && x<w-1 && y>0 && y<h-1)
    {
        int gx =
            -in[(y-1)*w+(x-1)] -2*in[y*w+(x-1)] -in[(y+1)*w+(x-1)]
            +in[(y-1)*w+(x+1)] +2*in[y*w+(x+1)] +in[(y+1)*w+(x+1)];

        int gy =
            -in[(y-1)*w+(x-1)] -2*in[(y-1)*w+x] -in[(y-1)*w+(x+1)]
            +in[(y+1)*w+(x-1)] +2*in[(y+1)*w+x] +in[(y+1)*w+(x+1)];

        int mag = abs(gx)+abs(gy);
        out[y*w+x] = (mag>255)?255:mag;
    }
}

void save_png(const char* filename, unsigned char* img, int w, int h)
{
    unsigned char* rgb = (unsigned char*)malloc(w*h*3);

    for(int i=0;i<w*h;i++)
    {
        rgb[i*3]=img[i];
        rgb[i*3+1]=img[i];
        rgb[i*3+2]=img[i];
    }

    stbi_write_png(filename,w,h,3,rgb,w*3);

    free(rgb);
}

int main(int argc,char** argv)
{
    if(argc<2)
    {
        printf("Usage: ./gpu_filter image.png\n");
        return 1;
    }

    int w,h,c;

    unsigned char* img = stbi_load(argv[1],&w,&h,&c,3);

    if(!img)
    {
        printf("Failed to load image\n");
        return 1;
    }

    printf("Loaded %dx%d image\n",w,h);

    unsigned char *d_rgb,*d_gray,*d_out;

    cudaMalloc(&d_rgb,w*h*3);
    cudaMalloc(&d_gray,w*h);
    cudaMalloc(&d_out,w*h);

    cudaMemcpy(d_rgb,img,w*h*3,cudaMemcpyHostToDevice);

    dim3 block(BLOCK,BLOCK);
    dim3 grid((w+BLOCK-1)/BLOCK,(h+BLOCK-1)/BLOCK);

    grayscale<<<grid,block>>>(d_rgb,d_gray,w,h);

    unsigned char *h_gray = (unsigned char*)malloc(w*h);
    unsigned char *h_blur = (unsigned char*)malloc(w*h);
    unsigned char *h_edge = (unsigned char*)malloc(w*h);
    unsigned char *h_thresh = (unsigned char*)malloc(w*h);

    cudaMemcpy(h_gray,d_gray,w*h,cudaMemcpyDeviceToHost);

    blur<<<grid,block>>>(d_gray,d_out,w,h);
    cudaMemcpy(h_blur,d_out,w*h,cudaMemcpyDeviceToHost);

    sobel<<<grid,block>>>(d_gray,d_out,w,h);
    cudaMemcpy(h_edge,d_out,w*h,cudaMemcpyDeviceToHost);

    threshold<<<grid,block>>>(d_gray,d_out,w,h);
    cudaMemcpy(h_thresh,d_out,w*h,cudaMemcpyDeviceToHost);

    save_png("data/output_gray.png",h_gray,w,h);
    save_png("data/output_blur.png",h_blur,w,h);
    save_png("data/output_edge.png",h_edge,w,h);
    save_png("data/output_thresh.png",h_thresh,w,h);

    printf("Outputs saved in data/\n");

    cudaFree(d_rgb);
    cudaFree(d_gray);
    cudaFree(d_out);

    free(img);
    free(h_gray);
    free(h_blur);
    free(h_edge);
    free(h_thresh);

    return 0;
}