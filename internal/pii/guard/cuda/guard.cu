// CUDA counterpart of guard/bert.go. Preserve accumulation and quantization
// order, including the float32 exp approximation. Compile without FMA.
#define KERNEL extern "C" __global__ void
#define T threadIdx.x
#define B blockIdx.x
// One grid per layer. The y coordinate selects an independent window.
// Inputs never share attention or a quantization range.
#define Y int(blockIdx.y)
#define OFFSET (Y*512)
#define COUNT int(lengths[Y*513])
typedef unsigned int U;
__device__ float ex(float x) {
    if(x < -87.3f) return 0;
    float n=floorf(x*1.44269504088896341f+0.5f);
    x-=n*0.693359375f;
    x-=n*(-2.12194440e-4f);
    float y=((((1.9875691500e-4f*x+1.3981999507e-3f)*x+8.3334519073e-3f)*x+4.1665795894e-2f)*x+1.6666665459e-1f)*x+5.0000001201e-1f;
    return __uint_as_float(__float_as_uint(y*(x*x)+x+1.f)+((U)(int)n<<23));
}
__device__ float activation(float x) {
    float z=x*0.70710678118654752f, a=fabsf(z);
    float t=1.f/(1.f+0.3275911f*a);
    float e=1.f-(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*ex(-a*a);
    return 0.5f*x*(1.f+(z<0?-e:e));
}
__device__ float warpmax(float x) {
    for(int d=16;d;d/=2) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
    return x;
}
// Collect the next projection's exact interval while writing its input.
// Use a distinct pair per window and stage. No rounding or extra pass.
__device__ void publish(U *range,float lo,float hi) {
    lo=warpmax(lo); hi=warpmax(hi);
    if(!(T%32)){
        atomicMax(range+2*Y,__float_as_uint(lo));
        atomicMax(range+2*Y+1,__float_as_uint(hi));
    }
}
template<bool Symmetric>
__device__ __forceinline__ void quantizeRows(const float *x,int k,const float *range,int2 *q,int *sums,float *scale,int *zp,const long long *lengths){
    if(B>=COUNT)return;
    x+=OFFSET*k; q+=OFFSET*(k/8); range+=2*Y; scale+=Y; zp+=Y; sums+=OFFSET;
    float s=(range[0]+range[1])/255.f;
    if(s==0)s=1;
    int z=min(255,__float2int_rn(range[0]/s));
    if(!B&&!T){*scale=s;*zp=z;}
    int sum=0;
    // Pack input tiles in the same order as the weight tiles. Four
    // lanes own the eight bytes each row supplies for one MMA step.
    for(int u=T;u<k/8;u+=blockDim.x){
        int i=u/4, lane=u%4;
        int a=B*k+i*32+lane*4;
        int2 two;
        #pragma unroll
        for(int half=0;half<2;half++){
            float4 val=*(const float4*)&x[a+half*16];
            U packed=0;
            #pragma unroll
            for(int d=0;d<4;d++){
                int v=max(0,min(255,__float2int_rn(((float*)&val)[d]/s)+z));
                if constexpr(!Symmetric)sum+=v;
                packed|=U(v)<<(8*d);
            }
            ((int*)&two)[half]=int(packed^0x80808080U);
        }
        q[(B/8)*k+i*32+(B%8)*4+lane]=two;
    }
    if constexpr(Symmetric)return;
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    __shared__ int part[4];
    if(!(T%32))part[T/32]=sum;
    __syncthreads();
    if(!T)sums[B]=part[0]+part[1]+part[2]+part[3];
}
KERNEL quantize(const float *x,int k,const float *range,int2 *q,int *sums,float *scale,int *zp,const long long *lengths){
    quantizeRows<false>(x,k,range,q,sums,scale,zp,lengths);
}
KERNEL pack(const float *x,int k,const float *range,int2 *q,int *sums,float *scale,int *zp,const long long *lengths){
    quantizeRows<true>(x,k,range,q,sums,scale,zp,lengths);
}
// A warp reuses each packed weight for M groups of sixteen rows.
template<bool Symmetric>
__device__ __forceinline__ void linearRows(const int2 *q,const int2 *w,int k,int cols,
              const int *sums,const float *scale,const int *zp,
              const float *ws,const int *wz,const int *sum,
              const float *bias,const float *smooth,float *out,U *limits,const long long *lengths){
    constexpr int M=Symmetric?4:2;
    int rows=COUNT;
    int rowbase=(B/(cols/32))*16*M;
    if(rowbase>=rows)return;
    q+=OFFSET*(k/8); sums+=OFFSET; scale+=Y; zp+=Y; out+=OFFSET*cols;
    const int r=rowbase+T/4,c=(B%(cols/32))*32;
    float lo=0,hi=0;
    int acc[M][4][4]={};
    #pragma unroll 2
    for(int i=0;i<k/32;i++){
        int2 b[4];
        #pragma unroll
        for(int j=0;j<4;++j)b[j]=w[(c+8*j)*(k/8)+i*32+T];
        #pragma unroll
        for(int u=0;u<M;u++){
            int off=(rowbase/8+2*u)*k+i*32+T;
            int2 top=q[off];
            int2 bot=q[off+k];
            int a0=top.x,a1=bot.x,a2=top.y,a3=bot.y;
            #pragma unroll
            for(int j=0;j<4;j++){
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(acc[u][j][0]),"+r"(acc[u][j][1]),"+r"(acc[u][j][2]),"+r"(acc[u][j][3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[j].x),"r"(b[j].y));
            }
        }
    }
    #pragma unroll
    for(int j=0;j<4;++j){
        #pragma unroll
        for(int x=0;x<M;x++){
            #pragma unroll
            for(int u=0;u<4;u+=2){
                int row=r+16*x+(u/2)*8,col=c+8*j+(T%4)*2;
                if(row>=rows)continue;
                int adj=Symmetric?0:sums[row]-k*(*zp);
                int2 wsums=*(const int2*)(sum+col),z=Symmetric?make_int2(0,0):*(const int2*)(wz+col);
                int a=acc[x][j][u]+(128-*zp)*wsums.x-z.x*adj;
                int b=acc[x][j][u+1]+(128-*zp)*wsums.y-z.y*adj;
                float2 factor=*(const float2*)(ws+col);
                float2 v=make_float2(a*((*scale)*factor.x),b*((*scale)*factor.y));
                if(bias){float2 y=*(const float2*)(bias+col);v.x+=y.x;v.y+=y.y;}
                if(smooth){
                    float2 y=*(const float2*)(smooth+col);
                    v.x=activation(v.x)*y.x;v.y=activation(v.y)*y.y;
                    lo=fmaxf(lo,-fminf(v.x,v.y));
                    hi=fmaxf(hi,fmaxf(v.x,v.y));
                }
                *(float2*)(out+row*cols+col)=v;
            }
        }
    }
    if(smooth)publish(limits,lo,hi);
}
KERNEL linear(const int2 *q,const int2 *w,int k,int cols,
              const int *sums,const float *scale,const int *zp,
              const float *ws,const int *wz,const int *sum,
              const float *bias,const float *smooth,float *out,U *limits,const long long *lengths){
    linearRows<false>(q,w,k,cols,sums,scale,zp,ws,wz,sum,bias,smooth,out,limits,lengths);
}
KERNEL symmetric(const int2 *q,const int2 *w,int k,int cols,
              const int *sums,const float *scale,const int *zp,
              const float *ws,const int *wz,const int *sum,
              const float *bias,const float *smooth,float *out,U *limits,const long long *lengths){
    linearRows<true>(q,w,k,cols,sums,scale,zp,ws,wz,sum,bias,smooth,out,limits,lengths);
}
// Serial reductions within a row match the CPU without changing the model.
KERNEL normalize(float *out,const float *skip,const float *bias,const float *w,const float *b,U *limits,const long long *lengths){
    if(B>=COUNT)return;
    out+=OFFSET*384; if(skip)skip+=OFFSET*384;
    constexpr int D=4;

    int lane=T%32,warp=T/32;
    float4 regs[12/D];
    {
        int row=B*4+warp;
        if(row>=COUNT)return;
        __shared__ __align__(16) float tile[4][384];
        float *buf=tile[warp];
        #pragma unroll
        for(int i=0;i<12/D;i++){
            int idx=row*384+i*32*D+lane*D;
            float4 a=*(float4*)&out[idx];
            if(skip){
                float4 residual=*(const float4*)&skip[idx],bb=*(const float4*)&bias[idx%384];
                #pragma unroll
                for(int j=0;j<D;j++)((float*)&a)[j]+=((float*)&residual)[j];
                #pragma unroll
                for(int j=0;j<D;j++)((float*)&a)[j]+=((float*)&bb)[j];
            }
            regs[i]=a;
            *(float4*)&buf[i*32*D+lane*D]=a;
        }
        __syncwarp();
        float mean=0,inv=0,lo=0,hi=0;
        if(!lane){
            #pragma unroll 32
            for(int i=0;i<384;i++)mean+=buf[i];
            mean/=384.f;
            float sum=0;
            #pragma unroll 32
            for(int i=0;i<384;i++){float v=buf[i]-mean;sum+=v*v;}
            inv=(float)(1.0/sqrt((double)(sum/384.f)+1e-12));
        }
        mean=__shfl_sync(0xffffffff,mean,0);inv=__shfl_sync(0xffffffff,inv,0);
        #pragma unroll
        for(int i=0;i<12/D;i++){
            int idx=i*32*D+lane*D;
            float4 a=regs[i],ww=*(const float4*)&w[idx],bb=*(const float4*)&b[idx];
            #pragma unroll
            for(int j=0;j<D;j++)((float*)&a)[j]=(((float*)&a)[j]-mean)*inv*((float*)&ww)[j]+((float*)&bb)[j];
            *(float4*)&out[row*384+idx]=a;
            #pragma unroll
            for(int j=0;j<D;j++){
                float v=((float*)&a)[j];
                lo=fmaxf(lo,-v);hi=fmaxf(hi,v);
            }
        }
        publish(limits,lo,hi);
    }
}
// Transpose K in shared memory to coalesce both loads and stores.
KERNEL layout(const float *qkv,float *kt,float *v,const long long *lengths){
    int n=COUNT, h=B%12,base=B/12*32;
    if(base>=n)return;
    int lane=T%32;
    qkv+=OFFSET*1152;kt+=OFFSET*384;v+=OFFSET*384;
    __shared__ float tile[32][33];
    #pragma unroll
    for(int i=T/32;i<32;i+=4){
        if(base+i<n){
            int a=(base+i)*1152+h*32+lane;
            tile[i][lane]=qkv[a+384];
            v[(h*n+base+i)*32+lane]=qkv[a+768];
        }
    }
    __syncthreads();
    if(base+lane<n){
        #pragma unroll
        for(int i=T/32;i<32;i+=4)kt[(h*32+i)*512+base+lane]=tile[lane][i];
    }
}
// Keep the scores in registers. Stage one tile at a time through shared
// memory for the two reductions that need strictly serial ordering.
KERNEL attention(const float *qkv,const float *kt,const float *v,float *out,U *limits,const long long *lengths) {
    // Eight queries per warp. Each tile contains four sets of 32 keys.
    // Out-of-range keys contribute zero to the serial sum.
    constexpr int R=8,L=4,D=2;
    int n=COUNT,h=B/(gridDim.x/12),row=(B%(gridDim.x/12))*R,lane=T;
    if(row>=n)return;
    qkv+=OFFSET*1152;kt+=OFFSET*384;v+=OFFSET*384;out+=OFFSET*384;
    __shared__ __align__(16) float tmp[R][32*L+4],queries[32][R];
    #pragma unroll
    for(int r=0;r<R;r++)queries[lane][r]=qkv[min(n-1,row+r)*1152+h*32+lane]*0.1767766952966369f;
    __syncwarp();
    float peak[R],reg[16][R];
    #pragma unroll
    for(int r=0;r<R;r++)peak[r]=-3.4e38f;
    #pragma unroll
    for(int j=0;j<16;j+=2){
        float a[2][R]={};
        if(j*32<n){
            #pragma unroll 8
            for(int i=0;i<32;i++){
                #pragma unroll
                for(int z=0;z<2;z++){
                    float k=kt[(h*32+i)*512+(z+j)*32+lane];
                    #pragma unroll
                    for(int r=0;r<R;r++)a[z][r]+=queries[i][r]*k;
                }
            }
        }
        #pragma unroll
        for(int z=0;z<2;z++){
            #pragma unroll
            for(int r=0;r<R;r++){
                reg[j+z][r]=((j+z)*32+lane<n)?a[z][r]:-3.4e38f;
                peak[r]=fmaxf(peak[r],reg[j+z][r]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++)peak[r]=warpmax(peak[r]);
    float sum=0;
    #pragma unroll
    for(int j=0;j<16;j+=L){
        if(j*32<n){
            #pragma unroll
            for(int z=0;z<L;z++){
                #pragma unroll
                for(int r=0;r<R;r++)tmp[r][z*32+lane]=reg[j+z][r]=ex(reg[j+z][r]-peak[r]);
            }
            __syncwarp();
            if(lane<R){
                #pragma unroll 32
                for(int k=0;k<32*L;k+=4){
                    float4 v=*(const float4*)&tmp[lane][k];
                    sum+=v.x; sum+=v.y; sum+=v.z; sum+=v.w;
                }
            }
            __syncwarp();
        }
    }
    float inv[R],f=lane<R?1.f/sum:0.f;
    #pragma unroll
    for(int r=0;r<R;r++)inv[r]=__shfl_sync(0xffffffff,f,r);
    int col=(lane%(32/D))*D,x=lane/(32/D);
    float acc[R/D][D]={};
    #pragma unroll
    for(int j=0;j<16;j+=L){
        if(j*32<n){
            #pragma unroll
            for(int z=0;z<L;z++){
                #pragma unroll
                for(int r=0;r<R;r++)tmp[r][z*32+lane]=reg[j+z][r]*inv[r];
            }
            __syncwarp();
            #pragma unroll 32
            for(int k=0;k<32*L && j*32+k<n;k++){
                float2 val=*(const float2*)&v[(h*n+j*32+k)*32+col];
                #pragma unroll
                for(int z=0;z<R/D;z++){
                    float a=tmp[x+z*D][k];
                    #pragma unroll
                    for(int d=0;d<D;d++)acc[z][d]+=a*((float*)&val)[d];
                }
            }
            __syncwarp();
        }
    }
    float lo=0,hi=0;
    #pragma unroll
    for(int z=0;z<R/D;z++){
        int p=row+x+z*D;
        if(p<n){
            *(float2*)&out[(p*12+h)*32+col]=*(float2*)acc[z];
            lo=fmaxf(lo,-fminf(acc[z][0],acc[z][1]));
            hi=fmaxf(hi,fmaxf(acc[z][0],acc[z][1]));
        }
    }
    publish(limits,lo,hi);
}
// Tokenization stays on the host. Only token IDs and classifier results
// cross the PCIe bus. The original uint8 embeddings stay quantized.
KERNEL embed(const long long *ids,const unsigned char *word,const int *zp,
             const float *scale,const float *types,const float *pos,
             const long long *positions,float *x, const long long *lengths){
    if(B>=COUNT)return;
    ids+=Y*513+1;x+=OFFSET*384;
    int index=(int)ids[B]*384,offset=(int)positions[B]*384;
    for(int i=T;i<384;i+=128) {
        float w=float(int(word[index+i])-zp[i])*scale[i];
        x[B*384+i]=(w+types[i])+pos[offset+i];
    }
}
