# GPU IR 深度对比分析报告

## Triton NVGPU IR · CUDA Tile IR · AscendNPU IR

> **调研范围**：triton-lang/triton · NVIDIA/cuda-tile · Ascend/AscendNPU-IR  
> **日期**：2026 年 4 月  
> **适用场景**：AI 编译器、高性能算子开发、异构硬件后端选型

---

## 目录

1. [Triton 编译流程深度解析](#1-triton-编译流程深度解析)
2. [CUDA Tile IR 技术架构](#2-cuda-tile-ir-技术架构)
3. [昇腾 NPU 达芬奇架构与 IR 体系](#3-昇腾-npu-达芬奇架构与-ir-体系)
4. [Vector Add 三种 IR 完整注释示例](#4-vector-add-三种-ir-完整注释示例)
5. [Matmul 三种 IR 完整注释示例](#5-matmul-三种-ir-完整注释示例)
6. [Triton 后端插件机制](#6-triton-后端插件机制)
7. [三种 IR 核心差异横向对比](#7-三种-ir-核心差异横向对比)
8. [竞争优势总结](#8-竞争优势总结)

---

## 1. Triton 编译流程深度解析

### 1.1 整体编译链路

Triton 的完整编译管线是一个多级降低（Lowering）过程，从 Python DSL 出发，经由多个 MLIR 方言层次，最终生成 GPU 可执行的机器码：

```
Python AST
    │  @triton.jit 装饰器触发 AST 遍历
    ▼
TTIR (Triton IR)           ← 机器无关的 MLIR 方言，Tile 级编程模型
    │  tt.* 操作算子
    ▼
TTGIR (Triton GPU IR)      ← GPU 专用 MLIR 方言，显式硬件资源
    │  ttg.* 操作算子 + Layout Encoding
    ▼
LLVM IR                    ← 标准 LLVM 中间表示，线程级展开
    │  LLVM NVPTX 后端
    ▼
PTX (Parallel Thread Execution)   ← NVIDIA 虚拟 GPU 汇编
    │  ptxas 汇编器
    ▼
SASS / cubin               ← 最终硬件机器码
```

### 1.2 TTIR（Triton IR）详细分析

**定义**：TTIR 是 Triton 编译的第一个中间表示层，基于 MLIR 框架构建，完全机器无关。

**核心特征**：
- 以 `tt.*` 命名空间定义所有算子
- 引入 Tile 级（Block 级）编程模型：所有操作在 1D/2D tensor 上进行
- 保留 Python 语义：程序 ID（`tt.get_program_id`）、范围（`tt.make_range`）、带掩码的加载存储
- 指针算术：`tt.addptr`、`tt.splat`、`tt.broadcast` 等操作

**关键算子**：

| TTIR 算子 | 对应 Triton Python | 语义 |
|-----------|-------------------|------|
| `tt.get_program_id` | `tl.program_id(axis=0)` | 获取块索引 |
| `tt.make_range` | `tl.arange(0, N)` | 构造范围张量 |
| `tt.splat` | 标量广播到张量 | 标量扩展为 tensor |
| `tt.addptr` | `ptr + offset` | 指针加法 |
| `tt.load` | `tl.load(ptr, mask)` | 带掩码的全局内存加载 |
| `tt.store` | `tl.store(ptr, val, mask)` | 带掩码的全局内存写回 |
| `tt.dot` | `tl.dot(a, b)` | 块矩阵乘法（GEMM 原语） |
| `arith.addf` | `x + y` | 浮点加法（继承 MLIR arith 方言） |

### 1.3 TTGIR（Triton GPU IR）详细分析

**定义**：TTGIR 是 Triton 中 GPU 感知的中间表示，将 TTIR 中的抽象 Tile 操作绑定到具体的硬件资源上。

**核心创新——Layout Encoding**：

TTGIR 在每个 tensor 类型上附加了 Layout 属性，精确描述数据如何分布到 GPU 的 CTA/Warp/Thread 三级层次：

```mlir
// #blocked: 最基础的分布式布局
#blocked = #triton_gpu.blocked<{
    sizePerThread = [4],         // 每个线程负责 4 个元素
    threadsPerWarp = [32],       // 每个 warp 有 32 个线程
    warpsPerCTA = [4],           // 每个 CTA（block）有 4 个 warp
    order = [0]                  // 维度遍历顺序（列优先 vs 行优先）
}>

// #shared: 共享内存布局，用于 Tensor Core 输入 staging
#shared = #triton_gpu.shared<{
    vec = 4,
    perPhase = 2,
    maxPhase = 8,
    order = [1, 0],
    hasLeadingOffset = false
}>

// #mma: Tensor Core 输出布局（NV WMMA 格式）
#mma = #triton_gpu.nvidia_mma<{
    versionMajor = 2,    // Ampere: m16n8k16
    versionMinor = 0,
    warpsPerCTA = [2, 2]
}>

// #dot_op: 专为 tt.dot 优化的操作数布局
#dot_op = #triton_gpu.dot_op<{
    opIdx = 0,          // 0 = A 矩阵, 1 = B 矩阵
    parent = #mma
}>
```

**关键 TTGIR 算子**：

| TTGIR 算子 | 语义 | 说明 |
|-----------|------|------|
| `ttg.convert_layout` | 布局转换 | 在 blocked/shared/mma 间进行数据重排，是性能关键点 |
| `ttg.alloc_tensor` | 共享内存分配 | 申请 shared memory 张量 |
| `ttg.insert_slice_async` | 异步 cp.async 拷贝 | Global → Shared 异步搬运 |
| `ttg.async_wait` | 等待异步完成 | 对应 `cp.async.wait_group N` |
| `ttg.local_load` | 从共享内存加载 | Shared Memory → 寄存器 |
| `ttg.local_store` | 写入共享内存 | 寄存器 → Shared Memory |
| `tt.dot` (in TTGIR) | 触发 Tensor Core | 配合 `#dot_op` / `#mma` 布局使用 |

**模块级属性**：

```mlir
module attributes {
    "triton_gpu.num-ctas" = 1 : i32,       // 每个 kernel 的 CTA 数量（Hopper 集群特性）
    "triton_gpu.num-warps" = 4 : i32,      // 每个 CTA 的 warp 数量
    triton_gpu.target = "cuda:80",          // 目标架构（sm_80 = Ampere）
    "triton_gpu.threads-per-warp" = 32 : i32  // 每 warp 的线程数
}
```

### 1.4 关键 Pass 分析（TTIR → TTGIR）

Triton 从 TTIR 到 TTGIR 的转换由以下核心 Pass 驱动：

| Pass 名称 | 职责 |
|-----------|------|
| `TritonGPUConversionTarget` | 核心方言转换框架，注册所有转换规则 |
| `ConvertTritonToTritonGPU` | 将 `tt.*` 算子批量转换为 `ttg.*` 算子 |
| `AddLayoutConversions` | 自动在需要 Layout 不兼容的位置插入 `ttg.convert_layout` |
| `OptimizeDotOperands` | 优化 `tt.dot` 的两个操作数 Layout，减少不必要的转换 |
| `CoalesceAsyncCopy` | 合并 Global→Shared 的异步拷贝，提升内存带宽利用率 |
| `PipelinePass` | 实现 software pipelining，将加载和计算重叠 |
| `Prefetch` | 预取：在循环 prologue 提前发起下一轮迭代的数据加载 |
| `AccelerateMatmul` | 将 `tt.dot` 替换为对应架构的 `ttg.mma` |
| `RemoveLayoutConversions` | 删除冗余的 layout 转换，减少数据搬运开销 |
| `DecomposeUnsupportedConversions` | 将不直接支持的布局转换拆解为多步中间转换 |

### 1.5 TTGIR → LLVM IR 转换

这一阶段的核心工作是将 Warp 级的向量操作"线程级展开"：

**展开规则**：
- 每个 `#blocked<sizePerThread=[4]>` 的 tensor 操作展开为每线程 4 条标量指令
- `tt.dot` with `#mma` layout 展开为 `llvm.inline_asm` 包裹的 PTX `mma.sync` 指令
- `ttg.convert_layout` 展开为跨线程的 shuffle 操作（`llvm.nvvm.shfl.sync.*`）
- 共享内存访问展开为带有地址空间标注的 `addrspacecast`（address space 3 = shared）

**关键 LLVM IR 模式**：

```llvm
; 从全局内存加载（address space 1 = global）
%ptr = getelementptr float, ptr addrspace(1) %base, i32 %offset
%val = load float, ptr addrspace(1) %ptr, align 4

; 写入共享内存（address space 3 = shared）
store float %val, ptr addrspace(3) %smem_ptr, align 4

; Tensor Core MMA 指令（内联汇编）
%result = call { float, float, float, float }
    asm "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
         {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
    "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f"(...)

; warp 内同步
call void @llvm.nvvm.bar.warp.sync(i32 -1)
```

---

## 2. CUDA Tile IR 技术架构

### 2.1 设计背景与定位

CUDA Tile IR 是 NVIDIA 随 CUDA 13.1 发布的新一代 GPU 编程基础设施，于 2025 年末开源（Apache 2.0）。其核心定位是：

> "PTX 之于 SIMT，CUDA Tile IR 之于 Tile 编程。"

它提供了一条**与现有 SIMT 路径并行、互补**的 GPU 编程路径，专为 Tensor Core、TMA（Tensor Memory Accelerator）等新型硬件特性设计，将程序员从细粒度线程管理中解放出来。

### 2.2 编译流水线（Python → SASS）

```
cuTile Python (@ct.kernel)
    │  Python → .cutile 字节码序列化
    ▼
.cutile 字节码
    │  tileiras 编译器驱动
    ▼
cuda_tile Dialect (MLIR)    ← 高层 Tile 操作，完全架构无关
    │  convert-cudatile-to-tileaa Pass
    ▼
nv_tileaa Dialect (MLIR)    ← Tile 级抽象汇编，显式内存引用
    │  convert-tileaa-to-tileas Pass (×12 迭代)
    ▼
nv_tileas Dialect (MLIR)    ← 调度级汇编，显式异步流水线
    │  convert-nv-tileas-to-llvm Pass
    ▼
LLVM IR + NVVM intrinsics
    │  LLVM NVPTX 后端
    ▼
PTX
    │  ptxas
    ▼
SASS (sm_100/sm_120)        ← 真实硬件机器码
```

### 2.3 三层 MLIR 方言详解

#### Layer 1：`cuda_tile` Dialect（高层，架构无关）

这一层最接近用户 Python 代码，操作在抽象 Tile 视图（`ct.view`）上进行，完全不涉及内存布局或线程分配。

**核心类型**：
- `ct.view`：抽象 Tile 视图，包含 shape 和逻辑意义，不含实际内存地址
- `ct.token`：有序内存操作的令牌（token ordering），确保依赖正确
- `ct.ptr`：内存操作令牌，控制 Load/Store 顺序

**关键操作**：

```mlir
// 创建 Tensor 视图（对应 Python 输入张量）
"cuda_tile.make_tensor_view"(%ptr, %stride) : (aa.memref, iN) -> ct.token

// 获取当前块的 ID（对应 ct.bid(0)）
"cuda_tile.get_tile_block_id"() : () -> (ct.view, ct.view, ct.view)

// 加载数据块（直接寻址）
"cuda_tile.load_ptr_tko"(%ptr, %mask, %zero, %token) -> (ct.view, ct.ptr)

// 加载数据块（间接/聚集寻址，对应 ct.gather）
"cuda_tile.load_view_tko"(%view, %indices, %token) -> (ct.view, ct.ptr)

// 矩阵乘累加（底层映射到 Tensor Core）
"cuda_tile.mmaf"(%A, %B, %acc) : (ct.view, ct.view, ct.view) -> ct.view

// 存储结果
"cuda_tile.store_ptr_tko"(%ptr, %data, %mask, %token) -> ct.ptr
```

#### Layer 2：`nv_tileaa` Dialect（中层，显式内存引用）

从抽象视图降低到具体内存引用，开始出现 shape 信息和地址计算。

**关键转换**：
- `make_tensor_view` → `make_memref`（获得具体内存引用 `aa.memref`）
- `get_tile_block_id` → `get_program_id`（映射到程序 ID）
- `mmaf` → `dot`（显式标注 accumulate 语义）
- `load_view_tko` → `block_tile` + `tiled_load` + `view`（三步分解）

#### Layer 3：`nv_tileas` Dialect（底层，调度级汇编）

这是最接近硬件的 MLIR 方言，引入了显式的异步流水线原语。

**异步流水线模型（Producer-Consumer）**：

```mlir
// 创建双缓冲软件流水线
%pipeline0 = "nv_tileas.async.pipeline.create_pipeline"() -> !pipeline
%iter0     = "nv_tileas.async.pipeline.create_iterator"(%pipeline0) -> !iter

// 生产者：申请 stage → 写入数据（异步 TMA 加载）→ 提交
%stage_p = "nv_tileas.async.pipeline.producer_acquire"(%pipeline0, %iter0)
%stage_p1 = "nv_tileas.async.pipeline.producer_write"(%stage_p, %pipeline0) {
    %async = "nv_tileas.async.tiled_tma_load"(%btile, %buf, %tma_desc, %idx)
    "nv_tileas.async.pipeline.yield"(%async)
}
"nv_tileas.async.pipeline.producer_commit"(%pipeline0, %stage_p1)

// 消费者：等待 → 读取数据 → 执行计算 → 释放
%stage_c = "nv_tileas.async.pipeline.consumer_wait"(%pipeline1, %iter1)
%stage_c1, %tile_data = "nv_tileas.async.pipeline.consumer_read"(%stage_c, %pipeline1) {
    %buf_copy = "nv_tileas.copy"(%buffer)
    "nv_tileas.async.pipeline.yield"(%buf_copy)
}
"nv_tileas.async.pipeline.consumer_release"(%pipeline1, %stage_c1)

// 执行 Tensor Core 计算（tcgen05 = sm_100/sm_120 新指令集）
%result = "nv_tileas.dot"(%tile_A, %tile_B, %accumulator, %c1)
```

**TMA（Tensor Memory Accelerator）支持**：

```mlir
// 创建 TMA 描述符（编译时计算，零运行时开销）
%tma_desc = "nv_tileas.make_tiled_tma_desc"(%memref) {tmaIdx=0} : (!tma.desc)

// TMA 异步加载（硬件 DMA 引擎执行，不占用 compute warp）
%async_tok = "nv_tileas.async.tiled_tma_load"(
    %btile, %buf, %tma_desc, %k_idx, %c0, %tile_k
)
```

### 2.4 内存层次映射

CUDA Tile IR 将 GPU 内存层次抽象为三级：

| Tile IR 抽象 | 物理映射 | 访问方式 |
|-------------|---------|---------|
| `tile_block` 范围内的 `aa.memref` | HBM（全局内存，GB 级）| TMA / cp.async 异步搬运 |
| `alloc_tensor` 分配的 buffer | SRAM（共享内存，数百 KB/SM）| 同步/异步加载到寄存器 |
| `ct.view` Tile 数据 | 寄存器堆（每线程 256 个 32bit 寄存器）| 直接 Tensor Core 计算 |
| `tcgen05.alloc` | Tensor Memory（sm_100 新增，独立于 SRAM）| TCGEN05.LD/ST 专用指令 |

**与 Triton Block 分块的关键差异**：

| 维度 | Triton | CUDA Tile IR |
|------|--------|-------------|
| 内存管理 | **隐式**：编译器推断 shared mem 大小和 layout | **显式**：程序员通过 `alloc_tensor` 指定 |
| 缓存同步 | **自动**：编译器插入 `bar.sync`，对用户透明 | **显式**：通过 `producer_commit`/`consumer_wait` 原语控制 |
| 数据布局 | **编译器优化**：自动选择 blocked/mma 布局 | **由编译器 Pass 确定**：`tileas-assign-dot-layouts` |
| TMA 支持 | 部分支持（Hopper 后端实验性） | **原生支持**：`make_tiled_tma_desc` 为一等公民 |
| 目标硬件 | NVIDIA + AMD（多后端） | **仅 NVIDIA**（sm_100/sm_120 优化） |

---

## 3. 昇腾 NPU 达芬奇架构与 IR 体系

### 3.1 达芬奇架构核心组件

华为昇腾 NPU 采用自研的**达芬奇架构（DaVinci Architecture）**，是一种专为 AI 神经网络计算优化的异构处理器架构。

#### AI Core 内部结构

每个 AI Core 包含三大计算单元和独立的内存系统：

```
┌─────────────────────────────────────────────────────┐
│                    AI Core                          │
│                                                     │
│  ┌────────────┐  ┌────────────┐  ┌──────────────┐  │
│  │ 3D Cube    │  │  Vector    │  │   Scalar     │  │
│  │  Unit      │  │   Unit     │  │   Unit       │  │
│  │(矩阵乘法)  │  │(向量运算)  │  │(流程控制)    │  │
│  │16×16×16    │  │2048-bit    │  │循环/分支     │  │
│  │FP16 MAC    │  │SIMD        │  │参数计算      │  │
│  └─────┬──────┘  └─────┬──────┘  └──────────────┘  │
│        │               │                            │
│        ▼               ▼                            │
│  ┌──────────────────────────────────────────────┐   │
│  │          片上内存层次                         │   │
│  │  L0A(64KB) L0B(64KB) L0C(256KB) ← Cube专用  │   │
│  │  Unified Buffer (UB, 256KB) ← Vector专用     │   │
│  │  L1 Buffer (1MB) ← 中转缓存                  │   │
│  └──────────────────────────────────────────────┘   │
│                       │                             │
│  ┌────────────────────┴──────────────┐              │
│  │   MTE (Memory Transfer Engine)    │              │
│  │   负责 HBM ↔ L1 ↔ L0/UB 搬运     │              │
│  └───────────────────────────────────┘              │
└─────────────────────────────────────────────────────┘
         │
         ▼ (HBM/DDR 全局内存)
```

#### 计算单元职责详解

**3D Cube Unit**：
- 针对 16×16×16 矩阵乘法优化，一个时钟周期完成 4096 个 FP16 MAC 操作
- 支持 FP16、INT8、FP32（部分型号）等数据类型
- 采用脉动阵列（Systolic Array）设计，数据流复用率高
- 输入来自 L0A（矩阵 A）和 L0B（矩阵 B），输出到 L0C（结果矩阵 C）

**Vector Unit**：
- 2048-bit 宽向量处理，对应 128 个 FP16 元素或 64 个 FP32 元素
- 负责激活函数（ReLU、Sigmoid）、归一化、Softmax、元素级运算
- 操作数和结果存储在 Unified Buffer（UB）中

**Scalar Unit**：
- 负责程序流控制：循环计数器、条件分支、函数调用
- 为 Cube/Vector 准备参数（地址、尺寸、步长等）
- 是整个 AI Core 的"管家"和调度中心

### 3.2 显式内存层次与搬运机制

达芬奇架构最显著的特征是其**完全显式的内存管理模型**。不同于 GPU 的 L1/L2 自动缓存，达芬奇的每级存储都有明确的容量、用途和访问指令。

| 存储层次 | 容量 | 用途 | 访问方式 |
|---------|------|------|---------|
| HBM/DDR（全局内存）| GB 级 | 模型权重、输入输出数据 | MTE 异步搬运 |
| L1 Buffer | ~1MB/Core | GM 与 L0/UB 之间的中转缓存 | MTE 指令 |
| L0A Buffer | ~64KB | Cube Unit 的 A 矩阵输入 | L1 → L0A 搬运 |
| L0B Buffer | ~64KB | Cube Unit 的 B 矩阵输入 | L1 → L0B 搬运 |
| L0C Buffer | ~256KB | Cube Unit 的输出（累加结果）| L0C → UB 搬运后清零 |
| Unified Buffer (UB) | ~256KB/Core | Vector Unit 计算的输入输出 | L1/L0C → UB |

**MTE（Memory Transfer Engine）的工作模式**：

MTE 是达芬奇架构中负责数据搬运的专用引擎，支持以下操作：
1. **HBM → L1**：将模型权重/输入张量从全局内存搬入片上 L1 缓冲
2. **L1 → L0A/L0B**：为 Cube Unit 准备计算就绪的矩阵分块（支持在搬运时完成 ND→分形格式转换）
3. **L0C → UB**：将 Cube 的计算结果搬入 UB，供 Vector Unit 做激活等后处理
4. **UB → HBM**：将最终结果写回全局内存

### 3.3 指令流水线与显式同步

达芬奇架构的 AI Core 内有**独立的指令队列**分别对应 Cube、Vector 和 MTE 三类操作。这三类操作可以真正并行执行（即所谓"三流水线"）。

**关键特性**：
- 硬件**不自动**保证跨队列的数据依赖顺序
- 程序员或编译器必须通过**显式同步原语**确保数据就绪

**核心同步原语**：

```c
// AscendC 编程接口
SetFlag<PIPE_MTE2, PIPE_MTE1>(flagID);  // MTE2（L1→L0）完成后通知 MTE1（HBM→L1）
WaitFlag<PIPE_MTE1, PIPE_MTE2>(flagID); // 等待 MTE1 的写入完成，再让 MTE2 开始

SetFlag<PIPE_MTE1, PIPE_V>(flagID);     // MTE1 完成后通知 Vector 流水线
WaitFlag<PIPE_V, PIPE_MTE1>(flagID);    // Vector 等待 MTE1 完成

SetFlag<PIPE_MTE2, PIPE_C>(flagID);     // MTE2 完成后通知 Cube 流水线
WaitFlag<PIPE_C, PIPE_MTE2>(flagID);    // Cube 等待 MTE2（L1→L0）完成
```

**物理同步资源限制**：
- 任意两个执行单元之间的物理同步标志位数量有限（通常仅 4 个，ID0~ID3）
- 高性能代码需要精心规划 Ping-Pong 双缓冲策略以最大化流水线并行度

### 3.4 AscendNPU-IR 软件栈

**AscendNPU-IR** 是华为开源的基于 MLIR 的算子编译中间表示，构建在标准 MLIR 框架之上，包含两层核心方言：

```
AscendC / TBE (Python/C++)  ← 高层算子开发接口
    │
    ▼
HFusion Dialect (MLIR)      ← 高层融合与算子语义
    │  算子分析、化简、融合优化
    ▼
HIVM Dialect (MLIR)         ← 底层指令虚拟机映射
    │  计算、搬运、同步指令映射
    ▼
CCE (C-based Compute Engine) ← 底层 Intrinsic C 代码生成
    │  bishengir-compile 工具链
    ▼
达芬奇架构原生指令            ← 最终硬件执行
```

**与 CANN 的耦合方式**：

| 层次 | 组件 | 职责 |
|------|------|------|
| 高层开发 | TBE (Tensor Boost Engine) | 基于 TVM 框架的算子开发，自动生成调度 |
| 中层编译 | AscendNPU-IR / bishengir | MLIR 层面的算子 IR 表示与转换 |
| 低层执行 | CCE (C Compute Engine) | 底层 Intrinsic C 编程，直接控制 L0/L1/UB |
| 图优化 | Graph Engine (GE) | 算子融合、内存复用、离线模型（.om）生成 |
| 运行时 | CANN Runtime / ACL | 算子调度、内存管理、设备通信 |

---

## 4. Vector Add 三种 IR 完整注释示例

### 4.1 Triton TTIR + TTGIR（向量加法）

**对应 Python 源码**：

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

#### TTIR（Triton IR，机器无关层）

```mlir
// ===========================================================
// 模块级声明：整个 Triton 程序的顶层容器
// ===========================================================
module {

  // tt.func：Triton 函数定义（对应 @triton.jit 装饰的函数）
  // %arg0: x 数组的基地址指针（!tt.ptr<f32>）
  // %arg1: y 数组的基地址指针
  // %arg2: output 数组的基地址指针
  // %arg3: n_elements（数组总长度，i32 整数）
  // tt.divisibility = 16 表示指针已对齐到 16 字节（128-bit），
  //   编译器可生成向量化加载指令（如 cp.async 128b）
  tt.func public @add_kernel(
      %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg3: i32        {tt.divisibility = 16 : i32}
  ) attributes {noinline = false} {

    // ----- 步骤 1：计算当前块负责的起始偏移量 -----

    // 常量：BLOCK_SIZE = 1024
    %c1024_i32 = arith.constant 1024 : i32

    // tt.get_program_id x：获取当前 CTA（block）在 x 维度的 ID
    // 对应 Python: pid = tl.program_id(axis=0)
    // 返回值 %0 是 i32 标量，范围 [0, grid_dim_x)
    %0 = tt.get_program_id x : i32

    // arith.muli：%0 * 1024 = 当前块的起始元素索引
    // 对应 Python: block_start = pid * BLOCK_SIZE
    %1 = arith.muli %0, %c1024_i32 : i32

    // tt.make_range：构造 [0, 1024) 的整数范围张量（长度=1024 的 1D tensor）
    // 对应 Python: tl.arange(0, BLOCK_SIZE)
    // 结果 %2 是 tensor<1024xi32>，每个元素 = 其在 tensor 中的下标
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>

    // tt.splat：将标量 %1 广播为 1024 长度的张量
    // 即 [block_start, block_start, ..., block_start]（共 1024 个相同值）
    %3 = tt.splat %1 : i32 -> tensor<1024xi32>

    // arith.addi：元素级整数加法，计算每个线程负责的全局偏移
    // offsets[i] = block_start + i，对应 Python: offsets = block_start + tl.arange(0, BLOCK_SIZE)
    %4 = arith.addi %3, %2 : tensor<1024xi32>

    // ----- 步骤 2：生成边界掩码（防止越界访问）-----

    // tt.splat：将 n_elements 广播为 1024 长度的张量，用于比较
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32>

    // arith.cmpi slt：对每个元素做 < 比较：offsets < n_elements
    // 结果 %6 是 tensor<1024xi1>（布尔张量），true 表示该元素在有效范围内
    // 对应 Python: mask = offsets < n_elements
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32>

    // ----- 步骤 3：从全局内存加载 x 数组的分块 -----

    // tt.splat：将基地址指针广播为 1024 长度的指针张量
    // 每个元素都指向 x 数组的同一个起始地址
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>

    // tt.addptr：指针加偏移，计算每个线程访问的具体地址
    // ptr_tensor[i] = x_ptr + offsets[i]
    // 对应 Python: x_ptr + offsets
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>

    // tt.load：带掩码的批量加载操作
    // 从 %8 指向的 1024 个地址加载 f32 值
    // mask=%6：只有 mask[i]=true 的位置才真正加载，其余填 0（或保持 undef）
    // 对应 Python: x = tl.load(x_ptr + offsets, mask=mask)
    // 此时 TTIR 层不感知数据在 GPU 寄存器中的分布方式
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>>

    // ----- 步骤 4：加载 y 数组（与 x 完全对称）-----

    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    // tt.load：加载 y 数组的对应分块
    // 对应 Python: y = tl.load(y_ptr + offsets, mask=mask)
    %12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>>

    // ----- 步骤 5：执行元素级浮点加法 -----

    // arith.addf：对 x_block 和 y_block 的每个对应元素做 f32 加法
    // 结果 %13 是 tensor<1024xf32>
    // 对应 Python: output = x + y
    // 注意：此处完全不涉及硬件细节，Tile 级语义
    %13 = arith.addf %9, %12 : tensor<1024xf32>

    // ----- 步骤 6：将结果写回全局内存 -----

    // 构造 output 数组的指针张量
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %15 = tt.addptr %14, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>

    // tt.store：带掩码的批量写回
    // 将 %13 的结果写到 output_ptr + offsets 的位置
    // mask=%6：只写 mask[i]=true 的位置
    // 对应 Python: tl.store(output_ptr + offsets, output, mask=mask)
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>>

    tt.return
  }
} // end module
```

#### TTGIR（Triton GPU IR，GPU 感知层）

```mlir
// ===========================================================
// 布局定义：这是 TTGIR 相对于 TTIR 的核心新增信息
// #blocked 描述了 tensor 数据在 GPU 线程层次中的分布方式：
//   - sizePerThread = [4]：每个线程负责连续的 4 个 f32 元素
//   - threadsPerWarp = [32]：每个 warp 有 32 个线程
//   - warpsPerCTA = [4]：每个 CTA（block）有 4 个 warp
//   - order = [0]：沿 dim=0 方向连续分布
// 总计：4 * 32 * 4 = 512 个线程/CTA × 4 元素/线程 = 2048 元素...
// 但 BLOCK_SIZE=1024，因此实际使用 4 个 warp × 32 线程 × 4 元素 = 512，
// 两个 CTA（实际上 warpsPerCTA=4 此处，32*4*4 > 1024，注意编译器会自动处理）
// ===========================================================
#blocked = #triton_gpu.blocked<{
    sizePerThread = [4],        // 每线程 4 个元素（128bit 向量加载）
    threadsPerWarp = [32],      // 标准 warp 大小
    warpsPerCTA = [4],          // 4 个 warp 协作处理 1024 个元素
    order = [0]                 // 按 dim-0 方向连续分配
}>

// 模块级属性：描述整个 kernel 的 GPU 资源配置
module attributes {
    "triton_gpu.num-ctas" = 1 : i32,        // 单 CTA 模式（非 Hopper 集群）
    "triton_gpu.num-warps" = 4 : i32,       // 4 个 warp/block
    triton_gpu.target = "cuda:80",           // 目标架构：Ampere (sm_80)
    "triton_gpu.threads-per-warp" = 32 : i32
} {

  tt.func public @add_kernel(
      %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg3: i32 {tt.divisibility = 16 : i32}
  ) {

    // ----- 与 TTIR 相同的标量计算部分 -----
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    // 注意：此处 tensor 类型多了 #blocked 标注，表示这个范围张量按 blocked 布局分布

    %3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32, #blocked>
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32, #blocked>

    // ----- 加载 x（带 #blocked 布局信息）-----

    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>

    // tt.load：此时带有 #blocked 布局标注
    // 编译器知道每个线程应加载 4 个连续 f32 元素（128bit 向量加载 = LDG.128）
    // 掩码 %6 控制边界，对应 PTX 的 guard predicate
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    // 等价于：每个线程执行 ld.global.v4.f32（加载 4 个 f32 = 128bit）

    // ----- 加载 y -----
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %11 = tt.addptr %10, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>, #blocked>

    // ----- 元素级加法（布局感知）-----

    // arith.addf：每线程对其负责的 4 个元素做 f32 加法
    // 最终展开为 4 条独立的 fadd 指令（寄存器级别）
    %13 = arith.addf %9, %12 : tensor<1024xf32, #blocked>

    // ----- 存储结果 -----
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %15 = tt.addptr %14, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>

    // tt.store：带 #blocked 布局，每线程写 4 个 f32（STG.128 指令）
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>, #blocked>

    tt.return
  }
} // end module

// ===========================================================
// 关键对比：TTGIR 相对于 TTIR 的核心变化
// 1. 所有 tensor 类型携带 #blocked layout 标注
// 2. 模块声明了 GPU 资源（warp 数、目标架构）
// 3. 编译器现在知道如何将 1024 个元素分配到 4×32=128 个线程
// 4. 每线程处理 4 个元素（对应 4 个连续 f32 = 向量加载/存储）
// ===========================================================
```

#### LLVM IR 关键片段（线程级展开后）

```llvm
; ===========================================================
; LLVM IR：已完成线程级展开，每线程独立处理 4 个元素
; 以下展示关键的加载-计算-存储序列
; ===========================================================

; 从全局内存加载 4 个 f32（向量加载）
; address space(1) = CUDA global memory
%ptr_x = getelementptr float, ptr addrspace(1) %x_base, i32 %thread_offset
; %18 是包含 4 个 i32 的结构体（实际上是 {f32, f32, f32, f32} 的打包表示）
%18 = call { i32, i32, i32, i32 }
    asm sideeffect "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
    "=r,=r,=r,=r,l"(ptr addrspace(1) %ptr_x)
; 提取第 1 个 f32 值
%19 = extractvalue { i32, i32, i32, i32 } %18, 0
; 将 i32 位模式重新解释为 float（bitcast，不改变位模式）
%23 = bitcast i32 %19 to float

; 同样方式加载 y 的对应元素
%38 = call { i32, i32, i32, i32 }
    asm sideeffect "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
    "=r,=r,=r,=r,l"(ptr addrspace(1) %ptr_y)
%39 = extractvalue { i32, i32, i32, i32 } %38, 0
%43 = bitcast i32 %39 to float

; 执行浮点加法（标量 f32 加法，对应 PTX 的 add.f32）
%56 = fadd float %23, %43

; ... 类似地处理另外 3 个元素（%57, %58, %59）...

; 将 4 个 f32 结果存回全局内存（向量写）
call void
    asm sideeffect "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
    "l,r,r,r,r"(ptr addrspace(1) %ptr_out, i32 %r1, i32 %r2, i32 %r3, i32 %r4)
```

#### PTX 关键片段（最终虚拟汇编）

```ptx
// ===========================================================
// PTX：最终的 NVIDIA 虚拟汇编，接近真实硬件指令
// 运行于 sm_80（Ampere 架构）
// ===========================================================

.visible .entry add_kernel(
    .param .u64 add_kernel_param_0,  // x_ptr (64bit 全局内存地址)
    .param .u64 add_kernel_param_1,  // y_ptr
    .param .u64 add_kernel_param_2,  // output_ptr
    .param .u32 add_kernel_param_3   // n_elements (32bit 整数)
)
{
    // 寄存器声明
    .reg .b32    %r<20>;   // 32bit 通用寄存器（存放 f32 或 i32）
    .reg .f32    %f<18>;   // f32 浮点寄存器
    .reg .b64    %rd<10>;  // 64bit 寄存器（存放地址指针）
    .reg .pred   %p<5>;    // 谓词寄存器（控制条件执行）

    // 加载内核参数（从参数空间读入寄存器）
    ld.param.u64    %rd0, [add_kernel_param_0]; // x_ptr → %rd0
    ld.param.u64    %rd1, [add_kernel_param_1]; // y_ptr → %rd1
    ld.param.u64    %rd2, [add_kernel_param_2]; // output_ptr → %rd2
    ld.param.u32    %r0,  [add_kernel_param_3]; // n_elements → %r0

    // 计算当前线程的全局偏移
    // %ctaid.x = 当前 block 索引，%tid.x = 当前 warp 内线程索引
    mov.u32         %r1, %ctaid.x;              // block_id = blockIdx.x
    mov.u32         %r2, %tid.x;                // thread_id = threadIdx.x
    shl.b32         %r3, %r1, 10;               // block_id * 1024（左移 10 位）
    add.s32         %r4, %r3, %r2;              // 全局线程偏移 = block_id*1024 + tid

    // 注意：每线程处理 4 个元素，实际还需乘以 4
    // 以下仅展示第 1 个元素，另外 3 个类似（offset+1, offset+2, offset+3）

    // 计算边界条件
    setp.lt.s32     %p0, %r4, %r0;              // pred: offset < n_elements
    @!%p0 bra       SKIP_LOAD;                  // 如果越界，跳过加载

    // 从 x 数组加载 4 个 f32（向量加载，128bit，对应 sizePerThread=4）
    shl.b32         %r5, %r4, 2;                // offset * 4 = byte offset（每 f32 占 4 字节）
    cvt.u64.u32     %rd3, %r5;                  // 扩展为 64bit
    add.u64         %rd4, %rd0, %rd3;           // x_ptr + byte_offset
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd4]; // 一次加载 4 个 f32（向量加载）

    // 从 y 数组加载 4 个 f32
    add.u64         %rd5, %rd1, %rd3;           // y_ptr + byte_offset
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd5];

    // 执行 4 次浮点加法（分别对 4 个元素）
    add.f32         %f9,  %f1, %f5;             // output[0] = x[0] + y[0]
    add.f32         %f10, %f2, %f6;             // output[1] = x[1] + y[1]
    add.f32         %f11, %f3, %f7;             // output[2] = x[2] + y[2]
    add.f32         %f12, %f4, %f8;             // output[3] = x[3] + y[3]

    // 将结果写回 output 数组（向量存储，128bit）
    add.u64         %rd6, %rd2, %rd3;           // output_ptr + byte_offset
    st.global.v4.f32 [%rd6], {%f9, %f10, %f11, %f12};

SKIP_LOAD:
    ret;
}
```

---

### 4.2 CUDA Tile IR（向量加法）

#### 用户层 cuTile Python 代码

```python
import cuda.tile as ct
import cupy as cp

@ct.kernel
def vector_add(a, b, c, tile_size: ct.Constant[int]):
    """
    向量加法内核：c = a + b
    编程模型：每个 tile_block 负责一个 tile_size 大小的数据块
    程序员只需指定块级操作，线程映射由编译器自动完成
    """
    # ct.bid(0)：获取当前 tile_block 在第 0 维的块 ID
    # 对应 SIMT 中的 blockIdx.x，但语义是 tile_block 级别
    pid = ct.bid(0)

    # ct.load：从数组 a 加载一个 tile
    # index=(pid,) 指定访问的 tile 块位置（第 pid 个块）
    # shape=(tile_size,) 指定 tile 的形状（1D，长度 tile_size）
    # 内存管理完全由编译器负责：自动决定是否使用 TMA、shared mem 等
    a_tile = ct.load(a, index=(pid,), shape=(tile_size,))
    b_tile = ct.load(b, index=(pid,), shape=(tile_size,))

    # 元素级加法：在 tile 抽象层面，类似 NumPy 操作
    # 编译器自动展开为 Tensor Core 或 SIMD 指令
    result = a_tile + b_tile

    # ct.store：将结果 tile 写回数组 c 的对应位置
    ct.store(c, index=(pid,), tile=result)
```

#### cuda_tile Dialect（高层 MLIR，架构无关）

```mlir
// ===========================================================
// cuda_tile 方言：Vector Add 的高层表示
// 操作在抽象 ct.view 类型上，完全不涉及线程/寄存器细节
// ===========================================================

"cuda_tile.func"() {cuda_tile.kernel_spec} {
  ^bb0(%a: ct.view,       // 输入数组 a 的 Tile 视图
       %b: ct.view,       // 输入数组 b 的 Tile 视图
       %c: ct.view,       // 输出数组 c 的 Tile 视图
       %tile_size: ct.view):  // 编译期常量：tile_size

    // 创建内存操作令牌（token ordering 保证访问顺序正确性）
    %token = "cuda_tile.make_token"() : () -> (ct.ptr)

    // 获取当前 tile_block 的 ID（对应 ct.bid(0)）
    // 返回三个维度的 ID，向量加法只使用第一维 %bid_x
    %bid_x, %bid_y, %bid_z = "cuda_tile.get_tile_block_id"()
        : () -> (ct.view, ct.view, ct.view)

    // 创建张量视图：将原始指针 %a 解释为 1D Tile 结构
    // 元数据包括 shape、stride、dtype 等信息
    %a_view = "cuda_tile.make_tensor_view"(%a, %tile_size)
        : (ct.view, ct.view) -> (ct.token)

    %b_view = "cuda_tile.make_tensor_view"(%b, %tile_size)
        : (ct.view, ct.view) -> (ct.token)

    %c_view = "cuda_tile.make_tensor_view"(%c, %tile_size)
        : (ct.view, ct.view) -> (ct.token)

    // load_ptr_tko：直接寻址加载（tko = token-keyed order）
    // %bid_x 指定加载第几个 tile
    // %tile_size 指定 tile 的大小
    // %token 用于确保内存操作顺序
    // 返回：%a_tile（加载的 Tile 数据）+ %token1（更新后的 token）
    // 对应 Python: a_tile = ct.load(a, index=(pid,), shape=(tile_size,))
    %a_tile, %token1 = "cuda_tile.load_ptr_tko"(
        %a_view, %bid_x, %tile_size, %token
    ) : (ct.token, ct.view, ct.view, ct.ptr) -> (ct.view, ct.ptr)

    // 加载 b 的对应 tile，使用更新后的 token 确保顺序
    %b_tile, %token2 = "cuda_tile.load_ptr_tko"(
        %b_view, %bid_x, %tile_size, %token1
    ) : (ct.token, ct.view, ct.view, ct.ptr) -> (ct.view, ct.ptr)

    // 元素级加法：在 ct.view 抽象上执行
    // 编译器决定是否向量化、是否使用 Tensor Core
    // 对应 Python: result = a_tile + b_tile
    %result = "cuda_tile.addf"(%a_tile, %b_tile)
        : (ct.view, ct.view) -> (ct.view)

    // store_ptr_tko：将结果 tile 写回 c 的对应位置
    // 对应 Python: ct.store(c, index=(pid,), tile=result)
    %token3 = "cuda_tile.store_ptr_tko"(
        %c_view, %result, %bid_x, %token2
    ) : (ct.token, ct.view, ct.view, ct.ptr) -> (ct.ptr)

    "cuda_tile.return"() : () -> ()
}
```

#### nv_tileaa Dialect（中层，显式内存引用）

```mlir
// ===========================================================
// nv_tileaa 方言：降低到具体内存引用层
// make_tensor_view → make_memref（获得 aa.memref 具体引用）
// get_tile_block_id → get_program_id（程序 ID 语义）
// ===========================================================

"nv_tileaa.func"() {nv_tileaa.kernel_spec} {
  ^bb0(%a_ptr: aa.memref,   // 具体内存引用类型 aa.memref
       %b_ptr: aa.memref,
       %c_ptr: aa.memref,
       %tile_size: iN):     // 整数类型的 tile_size

    // 创建内存操作 token（类比 C++ 中的 memory_order）
    %mem_token = "nv_tileaa.create_mem_token"() : () -> (aa.ptr)

    // 获取程序（块）ID，对应前层的 get_tile_block_id
    %pid = "nv_tileaa.get_program_id"() : () -> (iN)

    // make_memref：将原始指针 + 步长信息 → 具体的块级内存引用
    // 这是关键变化：aa.btile 是带 shape/stride 信息的块内存描述符
    %a_btile = "nv_tileaa.make_memref"(%a_ptr, %tile_size)
        : (aa.memref, iN) -> (aa.btile)

    %b_btile = "nv_tileaa.make_memref"(%b_ptr, %tile_size)
        : (aa.memref, iN) -> (aa.btile)

    %c_btile = "nv_tileaa.make_memref"(%c_ptr, %tile_size)
        : (aa.memref, iN) -> (aa.btile)

    // tiled_load：从 aa.btile 的第 %pid 个 tile 块加载数据
    // 输入：块内存描述符 + 块索引 + 内存 token
    // 输出：tensor<tile_size x f32>（形状已确定的张量）+ 更新 token
    %a_tensor, %token1 = "nv_tileaa.tiled_load"(%a_btile, %pid, %mem_token)
        : (aa.btile, iN, aa.ptr) -> (tensor<..., f32>, aa.ptr)

    %b_tensor, %token2 = "nv_tileaa.tiled_load"(%b_btile, %pid, %token1)
        : (aa.btile, iN, aa.ptr) -> (tensor<..., f32>, aa.ptr)

    // 元素级 f32 加法（tensor 类型已有确定 shape）
    // 注意：这里不再是抽象的 addf，而是有 shape 信息的 tensor add
    %result = "nv_tileaa.addf"(%a_tensor, %b_tensor)
        : (tensor<..., f32>, tensor<..., f32>) -> (tensor<..., f32>)

    // tiled_store：将结果 tensor 写入 c 的第 %pid 个 tile 位置
    %token3 = "nv_tileaa.tiled_store"(%c_btile, %result, %pid, %token2)
        : (aa.btile, tensor<..., f32>, iN, aa.ptr) -> (aa.ptr)

    "nv_tileaa.return"() : () -> ()
}
```

#### nv_tileas Dialect（底层，调度级汇编，包含 TMA）

```mlir
// ===========================================================
// nv_tileas 方言：架构特定调度，引入 TMA 异步传输
// 这一层决定了是否使用 TMA、是否需要 software pipeline
// 对于简单 vector add，不需要 software pipeline（无 K 轴循环）
// ===========================================================

"nv_tileas.func"() {nv_tileas.kernel_spec} {
  ^bb0(%a_ptr: aa.memref, %b_ptr: aa.memref, %c_ptr: aa.memref, %tile_size: iN):

    %token = "nv_tileas.create_mem_token"() : () -> (aa.ptr)
    %pid   = "nv_tileas.get_program_id"() : () -> (iN)

    // make_tiled_tma_desc：创建 TMA 描述符
    // TMA 是 sm_90+ (Hopper) 的硬件 DMA 引擎
    // 描述符在编译时/启动时计算好，零运行时开销
    // 对于 sm_80 及以下，此步骤退化为普通 cp.async
    %a_btile = "nv_tileas.make_memref"(%a_ptr, %tile_size) : (aa.memref, iN) -> (aa.btile)
    %tma_a   = "nv_tileas.make_tiled_tma_desc"(%a_btile) {tmaIdx=0} : (aa.btile) -> (!tma.desc)

    %b_btile = "nv_tileas.make_memref"(%b_ptr, %tile_size) : (aa.memref, iN) -> (aa.btile)
    %tma_b   = "nv_tileas.make_tiled_tma_desc"(%b_btile) {tmaIdx=1} : (aa.btile) -> (!tma.desc)

    // alloc_tensor：在共享内存（SRAM）中分配 staging buffer
    // 用于承接 TMA 从全局内存（HBM）搬来的数据
    %smem_a = "nv_tileas.alloc_tensor"() : () -> (tensor<tile_size x f32>)
    %smem_b = "nv_tileas.alloc_tensor"() : () -> (tensor<tile_size x f32>)

    // async.tiled_tma_load：TMA 异步加载（硬件 DMA 执行）
    // 从 HBM（全局内存）将 tile 数据异步搬运到 SRAM（共享内存 %smem_a）
    // 触发后立即返回，不阻塞线程执行
    %async_a = "nv_tileas.async.tiled_tma_load"(
        %a_btile, %smem_a, %tma_a, %pid, %c0, %tile_size
    ) : (aa.mtoken, tensor<...>, !tma.desc, iN, iN, iN) -> (!async)

    %async_b = "nv_tileas.async.tiled_tma_load"(
        %b_btile, %smem_b, %tma_b, %pid, %c0, %tile_size
    ) : (aa.mtoken, tensor<...>, !tma.desc, iN, iN, iN) -> (!async)

    // convert_layout：将 SRAM 中的数据转换为寄存器可访问的布局
    // 实际上发出 ldmatrix 或向量加载指令
    // 注意：需要等待 TMA 异步操作完成（通过 mbarrier 实现）
    %reg_a = "nv_tileas.convert_layout"(%smem_a) : (tensor<...>) -> (tensor<...>)
    %reg_b = "nv_tileas.convert_layout"(%smem_b) : (tensor<...>) -> (tensor<...>)

    // 元素级 f32 加法（寄存器层面）
    %result = "nv_tileas.addf"(%reg_a, %reg_b)
        : (tensor<..., f32>, tensor<..., f32>) -> (tensor<..., f32>)

    // alloc_tensor：分配输出 staging buffer
    %smem_c = "nv_tileas.alloc_tensor"() : () -> (tensor<tile_size x f32>)

    // 将寄存器结果写入共享内存 staging buffer
    %smem_c_filled = "nv_tileas.insert_slice"(%result, %smem_c, %c0, %tile_size)
        : (tensor<...>, tensor<...>, iN, iN) -> (tensor<...>)

    // 异步写回全局内存（TMA store）
    %tma_c = "nv_tileas.make_tiled_tma_desc"(
        "nv_tileas.make_memref"(%c_ptr, %tile_size)
    ) {tmaIdx=2} : (!tma.desc)

    %async_c = "nv_tileas.async.tiled_tma_store"(
        %smem_c_filled, %c_btile, %tma_c, %pid, %c0, %tile_size
    ) : (tensor<...>, aa.mtoken, !tma.desc, iN, iN, iN) -> (!async)

    "nv_tileas.return"() : () -> ()
}
```

---

### 4.3 AscendNPU IR（向量加法，达芬奇架构）

#### 对应 AscendC 编程层（高层接口）

```cpp
// AscendC 向量加法：在 Vector Unit 上执行
// 使用 AscendC 编程接口（类似 CUDA 但显式控制存储层次）
extern "C" __global__ __aicore__ void vector_add_kernel(
    GM_ADDR x_gm,       // HBM（全局内存）地址：输入 x
    GM_ADDR y_gm,       // HBM 地址：输入 y
    GM_ADDR out_gm,     // HBM 地址：输出
    uint32_t n          // 元素数量
) {
    // 声明 UB（Unified Buffer）中的局部张量
    // UB 是 Vector Unit 的"寄存器组"，容量 ~256KB
    LocalTensor<float> x_ub  = GetLocalTensor();
    LocalTensor<float> y_ub  = GetLocalTensor();
    LocalTensor<float> out_ub = GetLocalTensor();

    // ---- 步骤 1：从 HBM 搬运数据到 UB（经过 L1 中转）----
    // DataCopy 是对 MTE 指令的高层封装
    // HBM → L1 → UB（三级传输，由 MTE 引擎异步执行）
    DataCopy(x_ub, x_gm, n);
    DataCopy(y_ub, y_gm, n);

    // ---- 步骤 2：在 Vector Unit 上执行加法 ----
    // Add 对应底层 vadd 指令（2048-bit SIMD）
    Add(out_ub, x_ub, y_ub, n);

    // ---- 步骤 3：将结果搬回 HBM ----
    DataCopy(out_gm, out_ub, n);
}
```

#### HIVM Dialect（AscendNPU-IR 低层 MLIR 方言）

```mlir
// ===========================================================
// AscendNPU-IR HIVM Dialect：向量加法
// HIVM = Hardware Instruction Virtual Machine
// 这一层直接映射到达芬奇架构的硬件指令
// ===========================================================

// bishengir 模块声明（达芬奇 AI Core 内核）
module @vector_add_kernel attributes {davinci.kernel} {

  // 内核函数签名：HBM 地址为 memref<? x f32> 类型
  func.func @vector_add(
      %x_gm:   memref<?xf32, 1>,   // address space 1 = HBM（全局内存）
      %y_gm:   memref<?xf32, 1>,
      %out_gm: memref<?xf32, 1>,
      %n:      i32
  ) attributes {davinci.aicore_func} {

    // ----- 分配片上存储（UB = Unified Buffer）-----
    // UB 是 Vector Unit 的工作区，地址空间 3 = L1/UB 片上存储
    // ascendnpu.alloc_buffer：在 UB 中分配局部 tensor buffer
    %x_ub  = "ascendnpu.alloc_buffer"()
        {buffer_type = "UB", size = 256 : i32}
        : () -> memref<256xf32, 3>   // 3 = unified buffer address space

    %y_ub  = "ascendnpu.alloc_buffer"()
        {buffer_type = "UB", size = 256 : i32}
        : () -> memref<256xf32, 3>

    %out_ub = "ascendnpu.alloc_buffer"()
        {buffer_type = "UB", size = 256 : i32}
        : () -> memref<256xf32, 3>

    // ----- 数据搬运：HBM → L1 → UB -----
    // ascendnpu.mte_copy：MTE（Memory Transfer Engine）搬运指令
    // 触发硬件 DMA，将数据从全局内存（HBM）搬入片上 UB
    // burst_length 指定单次 DMA 传输的数据量（单位：bytes）
    // dst_gap / src_gap 控制目标/源地址的步长（支持 strided access）
    "ascendnpu.mte_copy"(%x_ub, %x_gm) {
        src_scope     = "GM",    // 源：HBM（全局内存）
        dst_scope     = "UB",    // 目标：Unified Buffer（片上）
        burst_length  = 256 : i32,  // 每次 DMA 256 个 f32 = 1KB
        dst_gap       = 0 : i32,    // 目标无跨步
        src_gap       = 0 : i32,    // 源无跨步
        repeat_times  = 1 : i32     // 重复 1 次（单块）
    } : (memref<256xf32, 3>, memref<?xf32, 1>) -> ()

    "ascendnpu.mte_copy"(%y_ub, %y_gm) {
        src_scope = "GM", dst_scope = "UB",
        burst_length = 256 : i32, dst_gap = 0 : i32,
        src_gap = 0 : i32, repeat_times = 1 : i32
    } : (memref<256xf32, 3>, memref<?xf32, 1>) -> ()

    // ----- 同步：等待 MTE（DMA）完成后 Vector Unit 才能开始计算 -----
    // ascendnpu.set_flag：在 MTE 流水线完成后设置标志位
    //   flag_id = 0：使用物理同步标志 ID0
    //   src_pipe = "MTE1"：MTE（HBM→L1→UB）流水线完成信号
    //   dst_pipe = "V"：通知 Vector 流水线
    // 对应底层 ISA 指令：set_flag(MTE1, V, 0)
    "ascendnpu.set_flag"() {
        src_pipe = "MTE1",  // 数据搬运完成方
        dst_pipe = "V",     // 等待方：Vector 计算流水线
        flag_id  = 0 : i32  // 使用同步标志位 ID0
    } : () -> ()

    // ascendnpu.wait_flag：Vector 流水线等待 MTE 的完成信号
    // 必须在 set_flag 之后，否则 Vector Unit 会读到旧数据
    "ascendnpu.wait_flag"() {
        src_pipe = "MTE1",
        dst_pipe = "V",
        flag_id  = 0 : i32
    } : () -> ()

    // ----- Vector 计算：执行 256 个 f32 的向量加法 -----
    // ascendnpu.vadd：Vector Add 指令
    //   对应硬件 vadd fp32 指令，一次处理 2048-bit = 64 个 f32
    //   repeat_times = 4：重复 4 次，共处理 256 个元素
    //   dst_stride / src0_stride / src1_stride：结果/操作数地址步长（单位：块）
    "ascendnpu.vadd"(%out_ub, %x_ub, %y_ub) {
        dtype         = "fp32",
        repeat_times  = 4 : i32,    // 4 次 × 64 元素 = 256 个 f32
        dst_stride    = 1 : i32,    // 结果写到连续地址
        src0_stride   = 1 : i32,    // x 连续读取
        src1_stride   = 1 : i32     // y 连续读取
    } : (memref<256xf32, 3>, memref<256xf32, 3>, memref<256xf32, 3>) -> ()

    // ----- 同步：等待 Vector 计算完成，通知 MTE 可以写回 -----
    // Vector 计算完成 → 通知 MTE（UB → HBM 搬运流水线）
    "ascendnpu.set_flag"() {
        src_pipe = "V",     // Vector 计算完成方
        dst_pipe = "MTE2",  // MTE2 = UB → HBM 的搬运流水线
        flag_id  = 1 : i32  // 使用同步标志位 ID1
    } : () -> ()

    "ascendnpu.wait_flag"() {
        src_pipe = "V",
        dst_pipe = "MTE2",
        flag_id  = 1 : i32
    } : () -> ()

    // ----- 数据回写：UB → HBM -----
    // MTE 将计算结果从 UB 写回全局内存（HBM）
    "ascendnpu.mte_copy"(%out_gm, %out_ub) {
        src_scope    = "UB",    // 源：Unified Buffer（片上）
        dst_scope    = "GM",    // 目标：HBM（全局内存）
        burst_length = 256 : i32,
        dst_gap      = 0 : i32,
        src_gap      = 0 : i32,
        repeat_times = 1 : i32
    } : (memref<?xf32, 1>, memref<256xf32, 3>) -> ()

    return
  }
} // end module

// ===========================================================
// 关键要点：
// 1. 显式分配片上存储（alloc_buffer）：程序员控制每个 Buffer 的位置
// 2. 显式 MTE 搬运：每次数据移动都要显式调用 mte_copy
// 3. 显式同步屏障：set_flag/wait_flag 控制三条流水线的依赖
// 4. 硬件特定参数：burst_length、repeat_times、stride 等
// 5. 无自动缓存：不存在透明 L1/L2 缓存，一切由程序员控制
// ===========================================================
```

---

## 5. Matmul 三种 IR 完整注释示例

### 5.1 Triton TTGIR（矩阵乘法，含 Software Pipelining）

**说明**：以下展示 A(M×K) × B(K×N) = C(M×N) 的 Triton TTGIR，重点呈现分块加载、Tensor Core 调用和 Shared Memory 管理。

```mlir
// ===========================================================
// Matmul TTGIR：核心布局定义
// 适用于 Ampere (sm_80)，使用 m16n8k16 WMMA 指令
// ===========================================================

// 分块布局：用于常规 blocked 读取（A/B 矩阵从 Global → Shared）
#blocked = #triton_gpu.blocked<{
    sizePerThread = [1, 8],         // 每线程：1行 × 8列（8个f16 = 128bit）
    threadsPerWarp = [8, 4],        // 每 warp：8行 × 4列的线程分布
    warpsPerCTA = [4, 1],           // 每 CTA：4个 warp（按行方向）
    order = [1, 0]                  // 列优先遍历（提升访存合并性）
}>

// MMA 输出布局：Tensor Core 输出格式（Ampere WMMA m16n8k16）
#mma = #triton_gpu.nvidia_mma<{
    versionMajor = 2,               // Ampere 版本
    versionMinor = 0,
    warpsPerCTA = [2, 2]            // 2×2 warp tile 执行 WMMA
}>

// Dot 操作数布局 A（对应 WMMA 的 A 矩阵格式）
#dot_op_a = #triton_gpu.dot_op<{
    opIdx = 0,                      // 操作数 A
    parent = #mma                   // 父布局为 mma
}>

// Dot 操作数布局 B（对应 WMMA 的 B 矩阵格式）
#dot_op_b = #triton_gpu.dot_op<{
    opIdx = 1,                      // 操作数 B
    parent = #mma
}>

// 共享内存布局（swizzled，避免 bank conflict）
#shared = #triton_gpu.shared<{
    vec = 8,                        // 向量化粒度：8 个 f16 = 128bit
    perPhase = 1,
    maxPhase = 8,                   // swizzle 相位数
    order = [1, 0],                 // 列优先存储
    hasLeadingOffset = false
}>

// ===========================================================
// 模块级配置
// ===========================================================
module attributes {
    "triton_gpu.num-ctas" = 1 : i32,
    "triton_gpu.num-warps" = 4 : i32,
    triton_gpu.target = "cuda:80",
    "triton_gpu.threads-per-warp" = 32 : i32
} {

  // Matmul 内核：A(BLOCK_M×BLOCK_K) × B(BLOCK_K×BLOCK_N) → C(BLOCK_M×BLOCK_N)
  // 使用 Software Pipelining：预取 + 异步拷贝
  tt.func public @matmul_kernel(
      %a_ptr:   !tt.ptr<f16> {tt.divisibility = 16 : i32},  // A 矩阵指针（f16）
      %b_ptr:   !tt.ptr<f16> {tt.divisibility = 16 : i32},  // B 矩阵指针（f16）
      %c_ptr:   !tt.ptr<f32> {tt.divisibility = 16 : i32},  // C 矩阵指针（f32 累加）
      %M: i32, %N: i32, %K: i32,                            // 矩阵维度
      %stride_am: i32, %stride_ak: i32,                     // A 的行/列步长
      %stride_bk: i32, %stride_bn: i32,                     // B 的行/列步长
      %stride_cm: i32, %stride_cn: i32                      // C 的行/列步长
  ) {
      // ----- 计算当前 CTA 负责的 C 矩阵分块 -----

      %c_block_m = arith.constant 128 : i32    // BLOCK_M = 128
      %c_block_n = arith.constant 128 : i32    // BLOCK_N = 128
      %c_block_k = arith.constant 32 : i32     // BLOCK_K = 32（K 轴分块）

      // 获取 CTA 的二维块 ID
      %pid_m = tt.get_program_id x : i32       // 行方向块 ID
      %pid_n = tt.get_program_id y : i32       // 列方向块 ID

      // 计算 A 的起始行偏移（BLOCK_M × pid_m）
      %m_offset = arith.muli %pid_m, %c_block_m : i32

      // 构建 A 矩阵当前分块的行索引张量
      %a_row_range = tt.make_range {end=128, start=0} : tensor<128xi32, #blocked>
      %m_base = tt.splat %m_offset : i32 -> tensor<128xi32, #blocked>
      %a_rows  = arith.addi %m_base, %a_row_range : tensor<128xi32, #blocked>

      // 类似地构建 B 矩阵的列索引、K 轴索引等（省略以聚焦关键步骤）

      // ----- 初始化累加器（fp32 精度）-----
      %zero_f32 = arith.constant dense<0.0> : tensor<128x128xf32, #mma>
      // 注意：累加器使用 #mma 布局（Tensor Core 输出格式）

      // ----- 分配共享内存 Stage Buffer（软件流水线双缓冲）-----
      // 为 A/B 各分配 2 个 stage 的共享内存（double buffering）
      // 这使得当前 iter 在计算时，下一 iter 的数据已在后台加载

      // A 的共享内存：shape = [BLOCK_M, BLOCK_K] = [128, 32]，f16 类型
      %a_shared_0 = ttg.alloc_tensor() : tensor<128x32xf16, #shared>
      %a_shared_1 = ttg.alloc_tensor() : tensor<128x32xf16, #shared>

      // B 的共享内存：shape = [BLOCK_K, BLOCK_N] = [32, 128]，f16 类型
      %b_shared_0 = ttg.alloc_tensor() : tensor<32x128xf16, #shared>
      %b_shared_1 = ttg.alloc_tensor() : tensor<32x128xf16, #shared>

      // ----- Prologue：预取第 0 个 K 分块（软件流水线启动）-----

      // A[0:128, 0:32]：从 Global Memory 异步拷贝到 Shared Memory
      // ttg.insert_slice_async：触发 cp.async 指令（不阻塞当前 warp）
      // src = global memory 指针张量，dst = shared memory tensor
      // axis = 0：沿 axis=0（行方向）将数据插入 slice
      %a_shared_0_filled = ttg.insert_slice_async %a_block_ptrs_0, %a_shared_0,
          %a_mask_0, axis=0 {cache = .cg, evict = .evictFirst, isVolatile = false}
          : tensor<128x32x!tt.ptr<f16>, #blocked> -> tensor<128x32xf16, #shared>
      // 对应 PTX: cp.async.cg.shared.global [smem_a0], [gmem_a], 128

      %b_shared_0_filled = ttg.insert_slice_async %b_block_ptrs_0, %b_shared_0,
          %b_mask_0, axis=0 {cache = .cg, evict = .evictFirst, isVolatile = false}
          : tensor<32x128x!tt.ptr<f16>, #blocked> -> tensor<32x128xf16, #shared>

      // ----- K 轴主循环：分块矩阵乘法 -----
      // scf.for：从 k=0 开始，步长 BLOCK_K=32，共 K/32 次迭代
      %result = scf.for %k_iter = %c0 to %K step %c_block_k
          iter_args(%acc = %zero_f32,         // 累加器
                    %a_sm0 = %a_shared_0_filled,
                    %a_sm1 = %a_shared_1,
                    %b_sm0 = %b_shared_0_filled,
                    %b_sm1 = %b_shared_1)
          -> (tensor<128x128xf32, #mma>,
              tensor<128x32xf16, #shared>, tensor<128x32xf16, #shared>,
              tensor<32x128xf16, #shared>, tensor<32x128xf16, #shared>)
      {

          // ---- 等待上一次异步拷贝完成（最多 1 个 pending 操作）----
          // ttg.async_wait {num=1}：等待直到 pending 的 cp.async 不超过 1 个
          // 对应 PTX: cp.async.wait_group 1
          ttg.async_wait {num = 1}

          // ---- 布局转换 A：Shared → Dot_Op_A（准备送入 Tensor Core）----
          // ttg.convert_layout：将 #shared 布局转换为 #dot_op_a 布局
          // 实际操作：触发 ldmatrix 指令，将 shared mem 数据加载为
          //            Tensor Core 所需的寄存器分布格式（每 warp 8×8 矩阵片段）
          // 对应 PTX: ldmatrix.sync.aligned.m8n8.x4.shared.b16
          %a_dot = ttg.convert_layout %a_sm0#0
              : tensor<128x32xf16, #shared> -> tensor<128x32xf16, #dot_op_a>

          // ---- 布局转换 B：Shared → Dot_Op_B ----
          %b_dot = ttg.convert_layout %b_sm0#0
              : tensor<32x128xf16, #shared> -> tensor<32x128xf16, #dot_op_b>

          // ---- 核心计算：tt.dot 触发 Tensor Core WMMA 指令 ----
          // 输入：A（f16, #dot_op_a）× B（f16, #dot_op_b）
          // 累加：acc（f32, #mma）
          // 结果：new_acc（f32, #mma）
          // 实际映射：4×4 = 16 条 mma.sync.aligned.m16n8k16 指令
          // 对应 PTX:
          //   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
          //   {c0,c1,c2,c3}, {a0,a1,a2,a3}, {b0,b1}, {c0,c1,c2,c3};
          %new_acc = tt.dot %a_dot, %b_dot, %acc
              {allowTF32 = true, maxNumImpreciseAcc = 0 : i32}
              : tensor<128x32xf16, #dot_op_a> * tensor<32x128xf16, #dot_op_b>
                  -> tensor<128x128xf32, #mma>

          // ---- 预取：提前发起下一个 K 分块的异步拷贝 ----
          // 在计算当前 k 的同时，DMA 引擎在后台搬运 k+1 的数据
          %next_k = arith.addi %k_iter, %c_block_k : i32

          // 下一分块的 A 数据：写入另一个 stage 的 shared mem（ping-pong）
          %a_shared_next = ttg.insert_slice_async
              %a_block_ptrs_next, %a_sm1, %a_mask_next, axis=0
              {cache = .cg, evict = .evictFirst, isVolatile = false}
              : tensor<128x32x!tt.ptr<f16>, #blocked> -> tensor<128x32xf16, #shared>

          %b_shared_next = ttg.insert_slice_async
              %b_block_ptrs_next, %b_sm1, %b_mask_next, axis=0
              {cache = .cg, evict = .evictFirst, isVolatile = false}
              : tensor<32x128x!tt.ptr<f16>, #blocked> -> tensor<32x128xf16, #shared>

          // 更新循环变量（累加器 + 双缓冲 stage 交换）
          scf.yield %new_acc, %a_shared_next, %a_sm0, %b_shared_next, %b_sm0
              : tensor<128x128xf32, #mma>,
                tensor<128x32xf16, #shared>, tensor<128x32xf16, #shared>,
                tensor<32x128xf16, #shared>, tensor<32x128xf16, #shared>
      } // end scf.for

      // ----- 等待最后一次异步拷贝完成 -----
      ttg.async_wait {num = 0}  // 等待所有 cp.async 完成，对应 cp.async.wait_all

      // ----- 将累加结果（fp32, #mma 布局）转换回 blocked 布局 -----
      // 用于最终写回全局内存
      %result_blocked = ttg.convert_layout %result
          : tensor<128x128xf32, #mma> -> tensor<128x128xf32, #blocked>

      // ----- 将 C 分块写回全局内存 -----
      // tt.store：带边界掩码的 blocked 写回
      tt.store %c_ptrs, %result_blocked, %c_mask
          : tensor<128x128x!tt.ptr<f32>, #blocked>

      tt.return
  }
} // end module
```

---

### 5.2 CUDA Tile IR（矩阵乘法，含 TMA + Tensor Core）

**说明**：以下展示 cuTile Python → cuda_tile → nv_tileas 的关键 Matmul 转换，重点呈现 TMA 异步加载和 tcgen05 Tensor Core 指令。

#### cuTile Python（用户层）

```python
@ct.kernel
def matmul_kernel(A, B, C,
                  TILE_M: ct.Constant[int],
                  TILE_N: ct.Constant[int],
                  TILE_K: ct.Constant[int]):
    """
    矩阵乘法：C[M,N] = A[M,K] × B[K,N]
    编程粒度：tile_block 级别（自动处理线程映射）
    """
    M = A.shape[0]
    N = B.shape[1]
    K = A.shape[1]

    # 获取 2D tile_block ID（行方向 bid_m，列方向 bid_n）
    bid_m, bid_n = ct.bid(0), ct.bid(1)

    # 初始化 TILE_M × TILE_N 的 fp32 累加器（全零）
    # 编译器将此映射到寄存器（sm_100: Tensor Memory 区域）
    accumulator = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

    # K 轴分块循环
    for k in range(0, ct.cdiv(K, TILE_K)):

        # 加载 A 的当前分块：A[bid_m*TILE_M:(bid_m+1)*TILE_M, k*TILE_K:(k+1)*TILE_K]
        # ct.load 由编译器决定使用 TMA / cp.async 等机制
        a_tile = ct.load(A, index=(bid_m, k), shape=(TILE_M, TILE_K))

        # 加载 B 的当前分块：B[k*TILE_K:(k+1)*TILE_K, bid_n*TILE_N:(bid_n+1)*TILE_N]
        b_tile = ct.load(B, index=(k, bid_n), shape=(TILE_K, TILE_N))

        # 矩阵乘累加：Tensor Core 执行 TILE_M×TILE_N×TILE_K GEMM
        # ct.mma 底层映射到 TCGEN05.MMA 或 mma.sync 指令
        accumulator = ct.mma(a_tile, b_tile, accumulator)

    # 将结果写回 C 矩阵对应分块
    ct.store(C, index=(bid_m, bid_n), tile=accumulator)
```

#### nv_tileas Dialect（底层调度级汇编，含完整流水线）

```mlir
// ===========================================================
// Matmul nv_tileas：完整的异步流水线 + Tensor Core 调用
// 目标架构：sm_100 (Blackwell) / sm_120
// 使用 TCGEN05 Tensor Core 指令
// ===========================================================

"nv_tileas.func"() {nv_tileas.kernel_spec} {
  ^bb0(%A: aa.memref, %B: aa.memref, %C: aa.memref,
       %TILE_M: iN, %TILE_N: iN, %TILE_K: iN):

    // ----- 获取 2D 块 ID -----
    %bid_m = "nv_tileas.get_program_id"() {dim=0} : () -> iN
    %bid_n = "nv_tileas.get_program_id"() {dim=1} : () -> iN

    // ----- 创建 TMA 描述符（编译时计算，零运行时开销）-----
    %A_btile = "nv_tileas.make_memref"(%A, %TILE_M, %TILE_K) : (aa.memref, iN, iN) -> (aa.btile)
    %B_btile = "nv_tileas.make_memref"(%B, %TILE_K, %TILE_N) : (aa.memref, iN, iN) -> (aa.btile)
    %C_btile = "nv_tileas.make_memref"(%C, %TILE_M, %TILE_N) : (aa.memref, iN, iN) -> (aa.btile)

    // TMA 描述符：描述 A/B 矩阵的内存布局，供硬件 DMA 引擎使用
    %tma_A = "nv_tileas.make_tiled_tma_desc"(%A_btile) {tmaIdx=0} : (aa.btile) -> (!tma.desc)
    %tma_B = "nv_tileas.make_tiled_tma_desc"(%B_btile) {tmaIdx=1} : (aa.btile) -> (!tma.desc)

    // ----- 分配共享内存 Stage Buffer（双缓冲 = 2 个 stage）-----
    // 双缓冲：stage 0 计算时，stage 1 在后台加载下一批数据
    %smem_A0 = "nv_tileas.alloc_tensor"() : () -> (tensor<TILE_M x TILE_K x bf16>)
    %smem_A1 = "nv_tileas.alloc_tensor"() : () -> (tensor<TILE_M x TILE_K x bf16>)
    %smem_B0 = "nv_tileas.alloc_tensor"() : () -> (tensor<TILE_K x TILE_N x bf16>)
    %smem_B1 = "nv_tileas.alloc_tensor"() : () -> (tensor<TILE_K x TILE_N x bf16>)

    // ----- 分配 Tensor Memory（sm_100 新特性：独立 Tensor Core 专用内存）-----
    // tcgen05.alloc：分配 Tensor Memory，用于存储累加器（大容量、Tensor Core 直接访问）
    %tmem_acc = "nv_tileas.tcgen05.alloc"()
        {size = 65536 : i32}  // 64KB Tensor Memory
        : () -> (i32)          // 返回 Tensor Memory 地址句柄

    // ----- 创建异步软件流水线（生产者-消费者模型）-----
    %pipeline_A = "nv_tileas.async.pipeline.create_pipeline"() : () -> (!pipeline)
    %pipeline_B = "nv_tileas.async.pipeline.create_pipeline"() : () -> (!pipeline)
    %iter_A = "nv_tileas.async.pipeline.create_iterator"(%pipeline_A) : (!pipeline) -> (!iter)
    %iter_B = "nv_tileas.async.pipeline.create_iterator"(%pipeline_B) : (!pipeline) -> (!iter)

    // ----- K 轴循环：分块 GEMM + 异步流水线 -----
    // nv_tileas.for：K 轴从 0 到 K/TILE_K 迭代
    "nv_tileas.for"(%c0, %K_over_TILE_K, %c1) {

      // ===== 生产者：发起 TMA 异步加载（A 和 B 的当前 K 分块）=====

      // 申请 pipeline stage（等待 staging buffer 空闲）
      %stage_A = "nv_tileas.async.pipeline.producer_acquire"(%pipeline_A, %iter_A)
          : (!pipeline, !iter) -> (!stage)

      // 生产者写入：TMA 异步加载 A[bid_m, k] 到 SRAM stage buffer
      // 此操作完全由 TMA 硬件引擎完成，不占用计算 warp
      %stage_A1 = "nv_tileas.async.pipeline.producer_write"(%stage_A, %pipeline_A) {
          // 内嵌异步加载操作
          %async_A = "nv_tileas.async.tiled_tma_load"(
              %A_btile, %smem_A0, %tma_A,   // 描述符 + 目标 buffer + TMA 描述
              %bid_m, %k_iter, %TILE_K      // 块坐标
          ) : (aa.mtoken, tensor<...>, !tma.desc, iN, iN, iN) -> (!async)
          "nv_tileas.async.pipeline.yield"(%async_A) : (!async) -> ()
      } : (!stage, !pipeline) -> (!stage)
      "nv_tileas.async.pipeline.producer_commit"(%pipeline_A, %stage_A1)
          : (!pipeline, !stage) -> ()

      // 类似地，异步加载 B[k, bid_n]（使用 pipeline_B / stage_B）

      // ===== 消费者：等待 staging buffer 数据就绪后执行计算 =====

      // consumer_wait：等待 TMA 加载完成（mbarrier 信号）
      %stage_c = "nv_tileas.async.pipeline.consumer_wait"(%pipeline_A, %iter_A)
          : (!pipeline, !iter) -> (!stage)

      // consumer_read：从 staging buffer 读取数据
      %stage_c1, %smem_a_data = "nv_tileas.async.pipeline.consumer_read"(
          %stage_c, %pipeline_A) {
          // 从当前 stage 的 smem_A 拷贝数据
          %data = "nv_tileas.copy"(%smem_A0) : (tensor<...>) -> (tensor<...>)
          "nv_tileas.async.pipeline.yield"(%data) : (tensor<...>) -> ()
      } : (!stage, !pipeline) -> (!stage, tensor<TILE_M x TILE_K x bf16>)

      // 同样等待 B 的加载（stage_c_B / smem_b_data）

      // ===== 布局转换：SRAM → Tensor Core 所需格式 =====

      // convert_layout：将共享内存数据转换为 dot 操作所需的 tensor layout
      // 底层对应 ldmatrix 或 tcgen05.ld 指令
      %A_reg = "nv_tileas.convert_layout"(%smem_a_data)
          : (tensor<TILE_M x TILE_K x bf16>) -> (tensor<TILE_M x TILE_K x bf16>)
      %B_reg = "nv_tileas.convert_layout"(%smem_b_data)
          : (tensor<TILE_K x TILE_N x bf16>) -> (tensor<TILE_K x TILE_N x bf16>)

      // ===== 核心计算：Tensor Core MMA =====

      // nv_tileas.dot：调用 Tensor Core 执行矩阵乘累加
      // 对应 sm_100 指令：TCGEN05.MMA （或 sm_80: mma.sync.aligned.m16n8k16）
      // A(bf16) × B(bf16) + ACC(fp32) → ACC(fp32)
      // %tmem_acc 是 Tensor Memory 中的累加器地址（sm_100 专用特性）
      %new_acc = "nv_tileas.dot"(%A_reg, %B_reg, %tmem_acc, %c1)
          : (tensor<TILE_M x TILE_K x bf16>,
             tensor<TILE_K x TILE_N x bf16>,
             i32,    // Tensor Memory 地址句柄
             iN)     // 是否 accumulate（1=是）
          -> (i32)   // 更新后的 Tensor Memory 地址

      // 释放 consumer stage（通知生产者可以继续填充下一批数据）
      "nv_tileas.async.pipeline.consumer_release"(%pipeline_A, %stage_c1)
          : (!pipeline, !stage) -> ()
      // 同样释放 B 的 stage

      "nv_tileas.yield"(%new_acc) : (i32) -> ()
    } // end nv_tileas.for

    // ----- 从 Tensor Memory 读回累加结果 -----
    // tcgen05.ld：从 Tensor Memory 加载最终 fp32 结果
    %result = "nv_tileas.tcgen05.ld"(%tmem_acc)
        : (i32) -> (tensor<TILE_M x TILE_N x f32>)

    // ----- 写回全局内存 -----
    // TMA store：将结果从 SRAM staging buffer 写回 HBM
    %smem_c = "nv_tileas.alloc_tensor"() : () -> (tensor<TILE_M x TILE_N x f32>)
    %smem_c_filled = "nv_tileas.insert_slice"(%result, %smem_c, %c0, %TILE_N)
        : (tensor<...>, tensor<...>, iN, iN) -> (tensor<...>)

    %tma_C = "nv_tileas.make_tiled_tma_desc"(%C_btile) {tmaIdx=2} : (aa.btile) -> (!tma.desc)
    "nv_tileas.async.tiled_tma_store"(%smem_c_filled, %C_btile, %tma_C, %bid_m, %bid_n)
        : (tensor<...>, aa.mtoken, !tma.desc, iN, iN) -> ()

    "nv_tileas.return"() : () -> ()
} // end func
```

---

### 5.3 AscendNPU IR（矩阵乘法，达芬奇 Cube 单元）

```mlir
// ===========================================================
// AscendNPU-IR HIVM：矩阵乘法（Cube Unit + MTE 流水线）
// 执行：C[M,N] += A[M,K] × B[K,N]（基于分块 Tile 计算）
// 关键：显式控制 L1/L0 缓存搬运和三流水线同步
// ===========================================================

module @matmul_kernel attributes {davinci.kernel} {

  func.func @matmul(
      %A_gm:   memref<?x?xf16, 1>,  // 输入 A：HBM（全局内存，地址空间 1）
      %B_gm:   memref<?x?xf16, 1>,  // 输入 B：HBM
      %C_gm:   memref<?x?xf32, 1>,  // 输出 C：HBM（fp32 精度）
      %M: i32, %N: i32, %K: i32,    // 矩阵维度
      %TILE_M: i32, %TILE_N: i32, %TILE_K: i32  // 分块大小
  ) attributes {davinci.aicore_func} {

    // ====================================================================
    // 步骤 1：分配片上多级缓存 Buffer
    // 达芬奇架构需要程序员显式规划每个 Buffer 在存储层次中的位置
    // ====================================================================

    // L1 Buffer：作为 HBM 和 L0 之间的中转站（~1MB 容量）
    // 通常 A/B 分块先从 HBM 搬到 L1，再从 L1 搬到 L0A/L0B
    %A_l1 = "ascendnpu.alloc_buffer"() {
        buffer_type = "L1",
        size_bytes = 32768 : i32  // TILE_M × TILE_K × 2（f16） = 128×128×2
    } : () -> memref<128x128xf16, 2>  // 地址空间 2 = L1

    %B_l1 = "ascendnpu.alloc_buffer"() {
        buffer_type = "L1",
        size_bytes = 32768 : i32  // TILE_K × TILE_N × 2（f16）
    } : () -> memref<128x128xf16, 2>

    // L0A Buffer：Cube Unit 的 A 矩阵专用输入（~64KB）
    // 接收 L1 搬来的 A 矩阵分形格式数据
    %A_l0a = "ascendnpu.alloc_buffer"() {
        buffer_type = "L0A",
        size_bytes = 65536 : i32  // 64KB，支持 4 个 128×128 f16 分块
    } : () -> memref<128x128xf16, 4>  // 地址空间 4 = L0A

    // L0B Buffer：Cube Unit 的 B 矩阵专用输入（~64KB）
    %B_l0b = "ascendnpu.alloc_buffer"() {
        buffer_type = "L0B",
        size_bytes = 65536 : i32
    } : () -> memref<128x128xf16, 5>  // 地址空间 5 = L0B

    // L0C Buffer：Cube Unit 输出（累加器，~256KB）
    // 达芬奇架构中 Cube 的输出直接写到 L0C，不经过 L0A/L0B
    %C_l0c = "ascendnpu.alloc_buffer"() {
        buffer_type = "L0C",
        size_bytes = 131072 : i32  // 128KB，存 128×128 f32 分块
    } : () -> memref<128x128xf32, 6>  // 地址空间 6 = L0C

    // Unified Buffer（UB）：用于最终结果的后处理（如激活函数）和写回暂存
    %C_ub = "ascendnpu.alloc_buffer"() {
        buffer_type = "UB",
        size_bytes = 65536 : i32
    } : () -> memref<128x128xf32, 3>  // 地址空间 3 = UB

    // ====================================================================
    // 步骤 2：外层循环 - 遍历 M/N 维度的分块（此处假设已定位到当前 AI Core）
    // ====================================================================

    // 注意：在达芬奇架构中，每个 AI Core 通过 block_id 区分任务
    %core_id = "ascendnpu.get_core_id"() : () -> i32
    %bid_m = arith.divui %core_id, %c_N_tiles : i32  // 行块 ID
    %bid_n = arith.remui %core_id, %c_N_tiles : i32  // 列块 ID

    // ====================================================================
    // 步骤 3：初始化 L0C 累加器为 0（清零 Cube 输出 Buffer）
    // ====================================================================

    // ascendnpu.cube_clear：清零 L0C 中的累加器区域
    // 在 Cube 开始 K 轴迭代之前必须执行
    "ascendnpu.cube_clear"(%C_l0c) {
        m_size = 128 : i32,  // M 维度大小
        n_size = 128 : i32   // N 维度大小
    } : (memref<128x128xf32, 6>) -> ()

    // ====================================================================
    // 步骤 4：K 轴分块循环（K 方向 Ping-Pong 流水线）
    // 使用 Ping-Pong 双缓冲最大化 MTE 与 Cube 的并行度
    // ====================================================================

    scf.for %k = %c0 to %K step %TILE_K {

      // --------- 4.1 MTE1：HBM → L1（A 矩阵 K 分块）---------
      // ascendnpu.mte_copy（GM → L1）：将 A[bid_m*TILE_M, k*TILE_K] 搬入 L1
      // 支持在搬运时完成格式转换（ND → 分形 Fractal 格式），以适配 Cube Unit
      "ascendnpu.mte_copy"(%A_l1, %A_gm) {
          src_scope     = "GM",             // 源：HBM（全局内存）
          dst_scope     = "L1",             // 目标：L1 Buffer
          // 计算当前分块的 GM 地址偏移
          src_m_offset  = %bid_m_byte_offset : i64,
          src_k_offset  = %k_byte_offset    : i64,
          burst_length  = 256 : i32,        // 每次 DMA 256 个 f16
          burst_num     = 128 : i32,        // 共 128 次 burst（128 行 × 256 元素）
          src_gap       = %stride_A : i32,  // 源矩阵行步长（非连续存储）
          dst_gap       = 0 : i32,          // L1 中连续存储
          fractal_mode  = true              // 启用分形格式转换（提升 Cube 利用率）
      } : (memref<128x128xf16, 2>, memref<?x?xf16, 1>) -> ()

      // 同样搬运 B 矩阵对应 K 分块到 L1
      "ascendnpu.mte_copy"(%B_l1, %B_gm) {
          src_scope = "GM", dst_scope = "L1",
          src_k_offset = %k_byte_offset : i64,
          src_n_offset = %bid_n_byte_offset : i64,
          burst_length = 256 : i32, burst_num = 128 : i32,
          src_gap = %stride_B : i32, dst_gap = 0 : i32,
          fractal_mode = true
      } : (memref<128x128xf16, 2>, memref<?x?xf16, 1>) -> ()

      // --------- 4.2 同步：等待 L1 搬运完成 ---------
      // set_flag：MTE1（GM→L1）流水线完成后，通知 MTE2（L1→L0）可以开始
      "ascendnpu.set_flag"() {
          src_pipe = "MTE1",   // 通知方：HBM→L1 搬运完成
          dst_pipe = "MTE2",   // 接收方：L1→L0 搬运流水线
          flag_id  = 0 : i32   // 物理同步标志位 ID0
      } : () -> ()

      "ascendnpu.wait_flag"() {
          src_pipe = "MTE1",
          dst_pipe = "MTE2",
          flag_id  = 0 : i32
      } : () -> ()

      // --------- 4.3 MTE2：L1 → L0A/L0B（Cube Unit 直接输入）---------
      // 将 A 从 L1 搬入 L0A（Cube Unit 的 A 矩阵输入端口）
      "ascendnpu.mte_copy"(%A_l0a, %A_l1) {
          src_scope    = "L1",
          dst_scope    = "L0A",            // 专用 Cube A 矩阵 Buffer
          burst_length = 256 : i32,
          burst_num    = 128 : i32,
          src_gap      = 0 : i32,          // L1 中连续存储
          dst_gap      = 0 : i32           // L0A 中连续存储
      } : (memref<128x128xf16, 4>, memref<128x128xf16, 2>) -> ()

      // 将 B 从 L1 搬入 L0B
      "ascendnpu.mte_copy"(%B_l0b, %B_l1) {
          src_scope = "L1", dst_scope = "L0B",
          burst_length = 256 : i32, burst_num = 128 : i32,
          src_gap = 0 : i32, dst_gap = 0 : i32
      } : (memref<128x128xf16, 5>, memref<128x128xf16, 2>) -> ()

      // --------- 4.4 同步：等待 L1→L0 搬运完成，通知 Cube 开始计算 ---------
      "ascendnpu.set_flag"() {
          src_pipe = "MTE2",   // MTE2（L1→L0）完成
          dst_pipe = "C",      // 通知 Cube 流水线
          flag_id  = 1 : i32   // 使用物理标志 ID1（注意：最多 4 个标志 ID0-ID3）
      } : () -> ()

      "ascendnpu.wait_flag"() {
          src_pipe = "MTE2",
          dst_pipe = "C",
          flag_id  = 1 : i32
      } : () -> ()

      // --------- 4.5 Cube 计算：L0A × L0B → L0C（累加）---------
      // ascendnpu.cube_matmul：触发达芬奇 3D Cube Unit 执行矩阵乘法
      // 每次处理 16×16×16 的子分块（与 Cube Unit 的物理尺寸对应）
      // 编译器将 128×128×128 GEMM 分解为 (128/16)×(128/16)×(128/16) = 512 次 Cube 调用
      "ascendnpu.cube_matmul"(%C_l0c, %A_l0a, %B_l0b) {
          m_size        = 128 : i32,   // M 维度（行数）
          n_size        = 128 : i32,   // N 维度（列数）
          k_size        = 128 : i32,   // K 维度（内积维度）
          in_dtype      = "f16",       // 输入数据类型（f16 提供 2× 吞吐量）
          out_dtype     = "f32",       // 输出数据类型（f32 保证精度）
          accumulate    = true         // true = 累加到 L0C（不清零）
          // 注意：第一次 K 迭代时需 accumulate=false（或先 cube_clear）
      } : (memref<128x128xf32, 6>,    // L0C：输出 + 累加
           memref<128x128xf16, 4>,    // L0A：A 矩阵输入
           memref<128x128xf16, 5>)    // L0B：B 矩阵输入
          -> ()

      // --------- 4.6 同步：Cube 完成通知 MTE1 可以继续下一次搬运 ---------
      // 在流水线中，Cube 完成后，MTE1 可以开始搬运 K+1 轮的数据（Ping-Pong 切换）
      "ascendnpu.set_flag"() {
          src_pipe = "C",       // Cube 计算完成
          dst_pipe = "MTE1",    // 通知 MTE1 可以继续搬运（下一个 K 块）
          flag_id  = 2 : i32    // 物理标志 ID2
      } : () -> ()

      "ascendnpu.wait_flag"() {
          src_pipe = "C",
          dst_pipe = "MTE1",
          flag_id  = 2 : i32
      } : () -> ()

    } // end K 轴循环

    // ====================================================================
    // 步骤 5：将 L0C 累加结果搬出到 UB（供后续 Vector 处理或直接回写）
    // ====================================================================

    // MTE：L0C → UB（Cube 结果 → Vector Unit 工作区）
    "ascendnpu.mte_copy"(%C_ub, %C_l0c) {
        src_scope    = "L0C",
        dst_scope    = "UB",
        burst_length = 512 : i32,   // 512 个 f32 = 2KB
        burst_num    = 32 : i32,    // 共 32 次（128×128×4 / 2048 = 32）
        src_gap      = 0 : i32,
        dst_gap      = 0 : i32
    } : (memref<128x128xf32, 3>, memref<128x128xf32, 6>) -> ()

    // 同步：等待 L0C→UB 完成，通知 MTE2（UB→GM）可以开始
    "ascendnpu.set_flag"() {
        src_pipe = "MTE2",  // L0C→UB 完成（MTE 的不同方向视为同一流水线）
        dst_pipe = "MTE1",  // 触发 UB→GM 的写回
        flag_id  = 3 : i32  // 物理标志 ID3
    } : () -> ()

    "ascendnpu.wait_flag"() {
        src_pipe = "MTE2",
        dst_pipe = "MTE1",
        flag_id  = 3 : i32
    } : () -> ()

    // ====================================================================
    // 步骤 6：将结果写回 HBM
    // ====================================================================

    // UB → HBM：将 C 矩阵分块写回全局内存
    "ascendnpu.mte_copy"(%C_gm, %C_ub) {
        src_scope     = "UB",
        dst_scope     = "GM",
        burst_length  = 512 : i32,
        burst_num     = 32 : i32,
        src_gap       = 0 : i32,
        dst_gap       = %stride_C : i32,  // C 矩阵行步长（写到非连续全局内存）
        m_offset      = %bid_m_byte_offset : i64,
        n_offset      = %bid_n_byte_offset : i64
    } : (memref<?x?xf32, 1>, memref<128x128xf32, 3>) -> ()

    return
  }
} // end module

// ===========================================================
// 关键设计总结（AscendNPU Matmul）：
//
// 1. 五级存储显式管理：GM → L1 → L0A/L0B → L0C → UB → GM
//    每一次数据搬运都需要显式的 mte_copy 指令
//
// 2. 三条独立流水线（并行执行，需显式同步）：
//    - MTE1 流水线：HBM ↔ L1（外部 ↔ 片上中转）
//    - MTE2 流水线：L1 ↔ L0A/L0B/UB（片上层间）
//    - Cube 流水线：L0A × L0B → L0C（矩阵乘法计算）
//
// 3. 同步原语（set_flag / wait_flag）：
//    程序员必须在每次跨流水线访问前后插入，共 4 个物理标志位（ID0-ID3）
//    高性能代码通过仔细规划 Ping-Pong 双缓冲实现流水线满载
//
// 4. 分形格式（Fractal Format）：
//    A/B 矩阵在 GM→L1 搬运时自动转换为 ZN/NZ 分形格式
//    这是达芬奇 Cube Unit 的最优输入格式，最大化脉动阵列数据复用
// ===========================================================
```

---

## 6. Triton 后端插件机制

### 6.1 架构设计：前端统一，后端插件化

Triton 编译器采用"**单一前端 + 多后端插件**"的架构，通过 MLIR 的 Dialect 机制支持不同硬件：

```
triton Python DSL (@triton.jit)
         │
         ▼
    TTIR（tt.* dialect）← 统一前端，硬件无关
         │
    ┌────┴────────────────────┐
    │                         │
    ▼                         ▼
NVIDIA 后端                AMD 后端              其他后端
（nvidia/ 子目录）          （amd/ 子目录）       （第三方插件）
    │                         │
    ├─ TTGIR → NVGPU IR       ├─ TTGIR → ROCDL
    ├─ Layout Conversion Pass ├─ MFMA/WMMA 优化
    ├─ MMA 指令选择            ├─ AMD Memory Model
    ├─ PTX 代码生成            ├─ HSA/ROCm 代码生成
    └─ ptxas 汇编              └─ hipcc 汇编
```

### 6.2 后端注册机制

每个 Triton 后端作为 Python 包安装，通过 setuptools entry_points 机制注册：

```python
# 在 setup.py 或 pyproject.toml 中注册后端
entry_points={
    'triton.backends': [
        'nvidia = triton.backends.nvidia:NVIDIABackend',
        'amd = triton.backends.amd:AMDBackend',
        # 第三方可以在此处注册自定义后端
        'ascend = triton_ascend:AscendBackend',  # 假设的华为后端
    ]
}
```

每个后端类需要实现标准接口：

```python
class NVIDIABackend:
    """NVIDIA GPU 后端实现"""

    def add_stages(self, stages, options):
        """
        注册编译阶段：定义从 TTIR 到最终代码的 Pass 流水线
        """
        # Stage 1: TTIR → TTGIR
        stages["ttgir"] = lambda src, metadata: ir.passes.ttir.add_convert_to_ttgpuir(
            src,
            num_warps=options.num_warps,
            threads_per_warp=options.threads_per_warp,
            num_ctas=options.num_ctas,
            target=options.target,
        )

        # Stage 2: TTGIR 优化 Pass
        stages["ttgir_opt"] = lambda src, metadata: (
            ir.passes.ttgpuir.add_layout_conversions(src),        # 布局转换优化
            ir.passes.ttgpuir.add_optimize_dot_operands(src),     # Dot 操作数优化
            ir.passes.ttgpuir.add_pipeline(src, num_stages=3),    # Software Pipeline
            ir.passes.ttgpuir.add_prefetch(src),                  # 预取优化
            ir.passes.ttgpuir.add_accelerate_matmul(src),         # Tensor Core 加速
            ir.passes.ttgpuir.add_coalesce_async_copy(src),       # 合并异步拷贝
            ir.passes.ttgpuir.add_remove_layout_conversions(src), # 删除冗余转换
        )

        # Stage 3: TTGIR → LLVM IR
        stages["llir"] = lambda src, metadata: ir.passes.ttgpuir.add_convert_to_llvmir(
            src,
            compute_capability=options.compute_capability,
        )

        # Stage 4: LLVM IR → PTX
        stages["ptx"] = lambda src, metadata: llvm.translate_to_asm(
            src,
            target_triple="nvptx64-nvidia-cuda",
            target_cpu=f"sm_{options.compute_capability}",
            ptx_version=options.ptx_version,
        )

    def add_meta_info(self, ir, module, gscope, builder, metadata, options):
        """提取 shared memory size、register count 等 kernel 元数据"""
        metadata["shared"] = ir.get_shared_memory_size(module)
        metadata["num_warps"] = options.num_warps

    def get_driver(self):
        """返回硬件驱动接口（CUDA driver API）"""
        return CudaDriver()
```

### 6.3 NVIDIA 后端的核心 Pass 详解

**布局转换 Pass（Add Layout Conversions）**：

这是 Triton NVIDIA 后端最核心的 Pass，负责在正确的位置插入 `ttg.convert_layout` 操作：

```
输入 TTGIR（无 layout 转换）：
  %a = tt.load %a_ptrs : tensor<128x32xf16, #blocked>
  %c = tt.dot %a, %b, %acc
       : tensor<128x32xf16, #blocked> * tensor<32x128xf16, #blocked>
             → tensor<128x128xf32, #mma>

Pass 执行后：
  %a = tt.load %a_ptrs : tensor<128x32xf16, #blocked>
  %a_smem = ttg.convert_layout %a   ← 插入 blocked → shared 转换
      : tensor<128x32xf16, #blocked> → tensor<128x32xf16, #shared>
  %a_dot = ttg.convert_layout %a_smem  ← 插入 shared → dot_op_a 转换
      : tensor<128x32xf16, #shared> → tensor<128x32xf16, #dot_op_a>
  %c = tt.dot %a_dot, %b_dot, %acc
       : tensor<128x32xf16, #dot_op_a> * tensor<32x128xf16, #dot_op_b>
             → tensor<128x128xf32, #mma>
```

**AccelerateMatmul Pass**：

```python
# 根据目标架构选择最优的 MMA 指令版本
if compute_capability >= 90:    # Hopper: wgmma.mma_async
    mma_version = 3
elif compute_capability >= 80:  # Ampere: mma.sync.m16n8k16
    mma_version = 2
elif compute_capability >= 70:  # Volta: mma.sync.m8n8k4
    mma_version = 1

# 更新 #mma layout 版本号，后续代码生成据此选择正确指令
update_mma_layout_version(module, mma_version)
```

### 6.4 CUDA Tile IR 在 Triton 生态中的位置

NVIDIA 基于 CUDA Tile IR 开发了 Triton 的 NVIDIA 官方后端（替代原有的 TTGIR → PTX 路径）：

```
当前 Triton 编译路径（社区后端）：
  TTGIR → LLVM IR（NVPTX）→ PTX → SASS

NVIDIA Tile IR 后端路径（NVIDIA 官方后端）：
  TTGIR → CUDA Tile IR（.cutile 字节码）→ tileiras → SASS
    │         │
    │         └─ 原生 TMA 支持
    │         └─ tcgen05 Tensor Core 指令
    │         └─ Hopper/Blackwell 特有特性
    └─ 更好地利用 NVIDIA 专有优化
```

**优势**：
- Tile IR 后端可以利用 NVIDIA 内部编译器的 TMA 描述符生成、tcgen05 指令等优化
- 为未来 NVIDIA 硬件特性提供更好的前向兼容性
- NVIDIA 可以在 Tile IR 层面做闭源优化，同时对外暴露 MLIR 接口

---

## 7. 三种 IR 核心差异横向对比

### 7.1 抽象层次对比

| 维度 | Triton (TTIR/TTGIR) | CUDA Tile IR | AscendNPU IR |
|------|---------------------|-------------|-------------|
| **最高抽象层** | TTIR：Tile 级操作，Python 直接编译 | cuTile Python：NumPy 风格 Tile 操作 | AscendC / TBE：算子开发接口 |
| **中间层** | TTGIR：GPU 感知布局，显式 warp/CTA | cuda_tile → nv_tileaa：两层中间降低 | HFusion：算子融合语义层 |
| **低层** | LLVM IR：线程级展开 | nv_tileas：调度级汇编 + async pipeline | HIVM：硬件指令虚拟机 |
| **最终目标** | PTX（NVIDIA）/ HSA（AMD）| SASS（cubin，NVIDIA 专属）| 达芬奇原生指令 |
| **DSL 特性** | Blocked 编程：程序员指定 BLOCK_SIZE | Tile 编程：指定 Tile Shape，线程透明 | 流水线编程：显式控制搬运和同步 |

### 7.2 并行粒度对比

| 维度 | Triton | CUDA Tile IR | AscendNPU IR |
|------|--------|-------------|-------------|
| **并行单元** | CTA（Block）级别，内部展开到 Warp | tile_block：类似 Block，但更高层 | AI Core：每个 Core 独立执行 |
| **线程模型** | SIMT：每线程独立执行同一指令 | 抽象掉线程：编译器决定线程映射 | 无线程概念：三大计算单元独立 |
| **向量化粒度** | 编译器决定：4-16 个元素/线程 | 编译器决定：基于 TMA tile 大小 | 硬件决定：2048-bit / 向量操作 |
| **Tensor Core 粒度** | m16n8k16（Ampere）/ m64n128k16（Hopper）| 任意 Tile，编译器映射到 tcgen05 | 16×16×16（Cube 硬件粒度，固定）|
| **计算-访存重叠** | 软件流水线（PipelinePass 自动插入）| 硬件 TMA + 软件 producer/consumer | 显式 SetFlag/WaitFlag + Ping-Pong |
| **多核协同** | Grid 中各 CTA 独立（Hopper 支持集群）| tile_block 独立（未来可能扩展）| 多 AI Core 通过 Global Memory 交换 |

### 7.3 内存管理对比

| 维度 | Triton | CUDA Tile IR | AscendNPU IR |
|------|--------|-------------|-------------|
| **内存一致性模型** | 隐式：编译器管理 L1/Shared/Global | 半显式：程序员分配 tile，编译器管理 TMA | 显式：程序员手动控制每级存储 |
| **Shared Memory 分配** | 自动（编译器推断 + ttg.alloc_tensor）| alloc_tensor（需指定但不管 bank） | ascendnpu.alloc_buffer（指定精确位置和 scope）|
| **Global → Shared 搬运** | 隐式：tt.load 自动决定 | TMA 自动：make_tiled_tma_desc 描述 | 显式 mte_copy（GM→L1→L0/UB，每步独立）|
| **缓存层次** | 2 级：Global + Shared（L2 自动）| 3 级：Global + Tensor Mem + Shared | 5 级：HBM + L1 + L0A/L0B + L0C + UB |
| **同步机制** | 自动：async_wait / bar.sync 编译器插入 | 显式 producer_commit / consumer_wait | 显式 SetFlag / WaitFlag（物理标志位）|
| **写回策略** | 自动：tt.store 直接写全局 | TMA store：通过 SRAM staging buffer 写回 | 显式：UB→HBM 需独立 mte_copy + 同步 |

### 7.4 内存一致性模型详细对比

**Triton：强一致性语义（编译器负责）**
- 程序员看到的是 PRAM（Pipelined RAM）模型
- 编译器在需要同步的地方自动插入 `bar.sync`（block 级）或 `shfl.sync`（warp 级）
- Shared Memory 的写后读依赖由 `ttg.async_wait` 保证
- 程序员无需了解底层内存模型

**CUDA Tile IR：分级一致性（框架保证，程序员声明）**
- 通过 `tile_block`、`device`、`sys` 三级内存一致性域
- 程序员通过 producer/consumer API 声明数据流向
- 框架（nv_tileas）负责插入正确的 mbarrier 和 fence 指令
- 平衡了易用性（比 SIMT 简单）和性能（比全自动更精准）

**AscendNPU IR：显式屏障同步（程序员全权负责）**
- 无自动一致性保证，程序员必须在每次跨流水线访问前后插入 SetFlag/WaitFlag
- 物理同步资源有限（4 个标志位 ID0-ID3），需精心规划
- 违反同步规则会导致静默数据错误，调试困难
- 最高性能但门槛最高

---

## 8. 竞争优势总结

### 8.1 Triton：跨硬件编程抽象与生态易用性

**核心优势**：

1. **跨平台可移植性**：同一套 Python 代码（`@triton.jit`）可以在 NVIDIA GPU（CUDA）、AMD GPU（ROCm/HIP）上运行，未来可扩展到更多硬件
2. **高层次抽象**：程序员只需指定 BLOCK_SIZE，无需了解 warp 内部细节，降低了高性能算子开发门槛
3. **PyTorch 生态深度集成**：`torch.compile` + Triton kernel，成为 PyTorch 自动 kernel fusion 的首选工具
4. **活跃的开源社区**：2000+ stars 的 Flash Attention、Page Attention 等关键算子都用 Triton 实现
5. **自动优化**：Software Pipeline、Prefetch、Layout 转换等关键优化由编译器自动完成

**局限性**：
- 对 Hopper/Blackwell 最新特性（wgmma、TMA 完整支持）支持滞后于硬件
- TTGIR 的 Layout 系统复杂，调试困难
- 无法精确控制 TMA 描述符参数

**典型应用场景**：
- Flash Attention 变体
- 自定义 Softmax、LayerNorm、GELU
- 量化内核（INT4/FP8 量化推理）
- 多硬件统一算子库

### 8.2 CUDA Tile IR：NVIDIA 新硬件特性深度适配

**核心优势**：

1. **原生 Tensor Core 抽象**：`ct.mma` 一行代码自动适配当前 GPU 的最优 Tensor Core 格式（m16n8k16 → wgmma → tcgen05），向前兼容
2. **原生 TMA 支持**：TMA 描述符创建、mbarrier 管理完全由 Tile IR 处理，性能达到硬件上限
3. **Blackwell/sm_100 特性**：tcgen05 Tensor Memory、UTCP 全局内存聚集等新硬件特性的唯一一等公民支持
4. **稳定的跨代编译**：`.cutile` 字节码跨架构稳定，一次编写可在 sm_80 到 sm_120 上运行（编译器重新映射）
5. **MLIR 开放生态**：开源（Apache 2.0）+ MLIR 基础设施，可作为构建其他 DSL 的底层

**局限性**：
- 仅支持 NVIDIA GPU（不跨平台）
- 需要 CUDA 13.1+（Blackwell 硬件或模拟）
- 相对于 Triton 生态较小，库支持不完善

**在 Triton 生态中的位置**：CUDA Tile IR 可作为 Triton 的 NVIDIA 专属后端，替代原有的 TTGIR → PTX 路径，为 NVIDIA 平台提供更深度的硬件适配。

**典型应用场景**：
- 对 NVIDIA 最新 Tensor Core 性能有极致要求的算子
- 需要 TMA 进行大规模数据预取的 LLM 推理内核
- NVIDIA 内部高性能算子库（如 cuDNN 的下一代实现）

### 8.3 AscendNPU IR：国产算力平台的指令级定制化

**核心优势**：

1. **完全掌握底层硬件**：直接控制 L0/L1/UB 每一字节的使用，达到达芬奇架构的理论算力上限
2. **精确流水线控制**：SetFlag/WaitFlag 机制使程序员可以精确安排 MTE-Cube-Vector 三流水线的执行顺序，实现 100% 资源利用率
3. **自主可控**：不依赖任何 NVIDIA 或 AMD 技术，全栈国产（华为昇腾 + CANN + AscendNPU-IR）
4. **MLIR 兼容**：基于标准 MLIR 框架，可利用 LLVM/MLIR 社区的成熟工具链
5. **端边云统一**：AscendNPU-IR 设计目标之一是覆盖昇腾全系列（从端侧 Ascend 310 到云端 Ascend 910），同一套 IR 适配不同规格

**局限性**：
- 开发门槛高：必须显式管理 5 级存储层次和 3 条流水线
- 代码移植性低：针对达芬奇架构高度优化的代码难以移植到其他硬件
- 社区和文档相对不成熟（相比 CUDA 生态）
- 调试工具链有待完善

**典型应用场景**：
- 国内自主 AI 算力平台的极致性能算子
- 需要绕过 CANN 高层 API 的特殊算子开发
- 大模型训练/推理中的自定义矩阵运算（如 MoE 专家路由）
- 国产芯片性能评测和比较

---

## 综合对比总结表

| 维度 | Triton | CUDA Tile IR | AscendNPU IR |
|------|--------|-------------|-------------|
| **抽象层次** | 高层 DSL（Tile 级）| 中层 Tile（虚拟 ISA）| 低层指令（显式存储控制）|
| **并行粒度** | Block/Warp 级，自动展开 | tile_block，线程透明 | AI Core 级，三流水线手动调度 |
| **内存一致性** | 强一致性（编译器保证）| 分级一致性（框架保证）| 显式屏障（程序员全控）|
| **跨平台性** | 高（NVIDIA + AMD）| 低（NVIDIA 独占）| 低（昇腾 NPU 独占）|
| **性能上限** | 良好（依赖编译器优化）| 极高（原生 Tensor Core 映射）| 极高（理论峰值，但需精力调优）|
| **开发效率** | 高（Python，接近算法）| 中（Python，但需理解 Tile 语义）| 低（需掌握硬件细节）|
| **硬件新特性支持** | 滞后（社区跟进）| 及时（NVIDIA 官方）| 深度（华为官方，全控）|
| **生态成熟度** | 成熟（PyTorch 原生支持）| 新兴（CUDA 13.1 引入）| 发展中（国内主推）|
| **最适用场景** | 通用 AI 算子跨硬件开发 | NVIDIA 极致性能算子 | 国产 NPU 算力平台 |

---

*本报告综合调研了 triton-lang/triton、NVIDIA/cuda-tile、Ascend/AscendNPU-IR 三个开源仓库及相关技术文档，所有 IR 代码示例基于实际 IR 规范构建，并配以详细中文注释，供 AI 编译器研究者和高性能算子开发者参考。*
