# Triton 变长合批中，为什么一个空张量会影响后续请求的打分？

> 基于 Triton Inference Server 2.63.0（r25.11） · 2026-12-24<br>
> [修复补丁](skip-empty.patch) · [CPU 复现脚本](repro/check.sh) · [测试源码](repro/test.cc) · [上游原始函数][iterator]

给同一批请求按顺序传入 `[101]`、`[]`、`[202]`，预期合批数据为 `[101, 202]`。在原版 CPU 测试中，把目标内存预填成 `-11`，得到 `[101, -11]`。改为预填 `-22`，得到 `[101, -22]`。**最后一个请求的输入没有写进目标缓冲区。**

问题出在公共 Backend 的 `BackendInputCollector::InputIterator`。它把“当前请求没有可读缓冲区”当成了“整个批次已经读完”。外层收到 `false` 就结束这个特征的拷贝。补丁将请求切换移到读取前，连续跳过空输入，直到找到下一块可读数据或遍历完所有请求。

**验证范围**　CPU 测试复现了输入漏拷贝，补丁修复了测试中的错误。模型若使用了未写入位置的数据，打分就可能随缓冲区原值变化。本文没有使用生产模型做 GPU 或 HTTP/gRPC 端到端推理，不能据此认定某次线上分数波动的根因。

## 1. 什么情况下会触发

### 1.1 一个特征为空，整个请求仍然有效

以推荐模型的 `history_ids` 为例。新用户没有历史点击，仍然可以有有效的 `user_id`、`item_id` 和其他特征。假设模型支持空序列，输入为 INT32，配置片段如下。

```protobuf
max_batch_size: 128
dynamic_batching {}
input [
  {
    name: "history_ids"
    data_type: TYPE_INT32
    dims: [-1]
    allow_ragged_batch: true
  }
]
batch_input [
  {
    kind: BATCH_ACCUMULATED_ELEMENT_COUNT_WITH_ZERO
    target_name: "history_offsets"
    data_type: TYPE_INT32
    source_input: "history_ids"
  }
]
```

[模型配置文档][dims]允许可变维取 0。[官方测试][zero]也包含零元素输入。这里的三个配置各有用途。

- `dims: [-1]` 表示特征长度可变。请求中的 `[1, 0]` 表示一个样本、零个元素。
- `dynamic_batching` 让调度器把不同请求放到同一次执行中。`allow_ragged_batch` 允许这个输入在请求之间长度不同。关闭它时，[Core 记录形状约束][shape]，[调度器遇到不兼容的输入就结束当前批次][scheduler]。
- 上述 `batch_input` 让 Triton 自动生成以 0 开头的累计元素数。支持这种 [Ragged Batching][ragged] 布局的模型用它从一维拼接数据中取出各样本的片段。模型也可以采用其他分段约定。

| 输入 | 含义 | 与本问题的关系 |
|---|---|---|
| `[1, 0]`，数据 `[]` | 一个样本的空序列 | 在普通数值输入路径上产生零个缓冲区 |
| `[1, 1]`，数据 `[0]` | 一个值为 0 的元素 | 有 4 字节数据，长度为 1 |
| `[1, 3]`，数据 `[]` | 声明 3 个元素，缺少数据 | 应由输入校验拒绝 |
| 省略必填特征 | 请求缺少必要输入 | 应由输入校验拒绝 |
| `TYPE_BYTES` 的 `[""]` | 一个空字符串 | 仍有长度前缀，部分后端还单独处理字符串 |

本文不讨论 batch 维为 0、标量、缺省的可选输入。若模型要求长度至少为 1，业务入口仍需按模型约定处理。

### 1.2 三个条件要同时成立

1. **同批次。** 对同一输入名，有一个请求的 `buffer_count == 0`，其后还有要拷贝的数据。以实际执行顺序为准，客户端发送顺序未必相同。
2. **走到复制逻辑。** 后端调用公共收集器的复制路径。[自动选择目标缓冲区][fast]时，若有效数据已经连续且内存类型允许，收集器可以直接返回原地址。因此只测“空 + 一个非空”可能复现不了。
3. **迭代器在入口遇到空输入。** 默认 [`coalesce_request_input=false`][default] 时，批首或批中的空输入都可能导致后续漏拷贝。开启连续内存合并后，内部循环能越过批中空输入，批首为空仍会触发。批尾为空没有后继数据可漏拷贝。

## 2. 从四个请求追踪到 24 字节内存

以下示例假定每个请求各含一个样本，每个非空输入占一个缓冲区。后端提供目标内存，关闭连续内存合并。

| 请求 | 请求索引 | `history_ids` | Shape | 缓冲区数 | 字节数 | 目标字节区间 |
|---|---:|---|---|---:|---:|---|
| A | 0 | `[11, 12, 13]` | `[1, 3]` | 1 | 12 | `[0, 12)` |
| B | 1 | `[]` | `[1, 0]` | 0 | 0 | `[12, 12)` |
| C | 2 | `[31, 32]` | `[1, 2]` | 1 | 8 | `[12, 20)` |
| D | 3 | `[41]` | `[1, 1]` | 1 | 4 | `[20, 24)` |

![A 占前 12 字节，B 不占空间。原版未写入 C 和 D 的 12 字节，补丁版写满 24 字节。](assets/buffer-layout.svg)

### 2.1 分段信息为什么仍然正确

这里有两种偏移量，单位不同，计算路径也不同。

- **模型的元素偏移** `history_offsets` 由 [Batch Input 生成逻辑][withzero] 写入起始 0，再由 [SetAccumulatedElementCount][counts] 逐个读取 Shape 并累加元素数。长度 `[3, 0, 2, 1]` 得到 `[0, 3, 3, 5, 6]`。
- **收集器的字节偏移** `buffer_offset` 由实际返回给 [ProcessTensor][process] 的数据块大小累加。每个 INT32 占 4 字节，正常写入位置依次为 0、12、20，最终偏移为 24。

B 对应区间 `[3, 3)`，两个相同的偏移值保留了它在批次中的位置。C 仍取 `data[3:5]`，D 仍取 `data[5:6]`。如果只写了 A，分段信息依旧能指向 C、D 应在的位置，那里却没有本次请求的数据。

例如，若模型按段求和，C 的正确结果应为 `31 + 32 = 63`。假设两个位置都残留了 99，模型将算出 198。这是说明打分机制的算例，实际模型受影响的程度取决于特征和算子。

### 2.2 数据从哪里消失

[HTTP 前端][http] 接受零字节输入。[Core 的 AppendData][append] 只在 `byte_size > 0` 时追加缓冲区，所以 [InputPropertiesForHostPolicy][properties] 可以合法地返回 `buffer_count = 0`。**缓冲区数和元素数不同。** 三个元素可以存放在一个缓冲区中，也可以跨多个缓冲区。

收集器按输入名分别创建迭代器。以下精简代码保留了决定拷贝是否继续的部分。

```cpp
size_t buffer_offset = 0;
InputIterator ii(requests_, request_count_, responses_, input_name,
                 host_policy_cstr_, coalesce_request_input_);
ContiguousBuffer input;
while (ii.GetNextContiguousInput(&input)) {
  // 省略暂存区和异步复制队列的处理
  need_sync_ |= SetInputTensor(
      input_name, input, buffer, buffer_byte_size, memory_type,
      memory_type_id, buffer_offset, use_pinned_memory_type, use_kernel, true);
  buffer_offset += input.memory_desc_.byte_size_;
}
```

`true` 表示本次拿到了可处理的数据块。`false` 会使外层退出，之后只处理已经排队的复制操作。外层不会再去问 C 和 D 有没有数据。[SetInputTensor 的容量检查][bounds] 能发现某次写入超过目标大小，却无法发现从未提交的写入。因而这个路径可能没有报错。

## 3. 原始迭代器在哪一步停下

[构造函数][iterator] 将请求索引和缓冲区索引置 0，把 `reach_end_` 置为 `false`，并加载第一个请求的同名输入及缓冲区数。

| 状态 | 用途 |
|---|---|
| `requests_`、`request_count_` | 执行批次中的请求数组和请求数。本例请求数为 4 |
| `curr_request_idx_` | 当前请求索引 |
| `curr_input_`、`input_name_` | 当前请求的输入对象和本次收集的特征名 |
| `curr_buffer_idx_`、`curr_buffer_cnt_` | 当前输入的下一个待读缓冲区索引、缓冲区总数 |
| `reach_end_` | 整批遍历是否已经结束 |
| `start_request_idx_`、`end_request_idx_` | 返回的数据块关联的原始请求索引范围 |

原版在函数入口执行以下判断。

```cpp
if (reach_end_ || (curr_buffer_idx_ >= curr_buffer_cnt_)) {
  return false;
}
```

**第一次调用**从 A 开始，`0 >= 1` 不成立。迭代器取出 A 的缓冲区，记录它来自请求 0，然后在返回前切换到 B。此时当前请求索引为 1，缓冲区索引和数量均为 0。外层拿到 A，提交 12 字节的复制。

**第二次调用**从 B 开始，入口判断为 `false || (0 >= 0)`，立即返回 `false`。虽然 `reach_end_` 仍为假，外层已经结束该输入的遍历。C 和 D 的同名特征都没有进入 `SetInputTensor`。其他特征由各自的迭代器独立处理。

## 4. 补丁如何修复遍历语义

[完整补丁](skip-empty.patch)只改公共 Backend 的 `src/backend_input_collector.cc` 内一个函数，新增 19 行，删除 19 行。它把默认路径下切换请求的时机从“返回上一块数据之前”移到“读取下一块数据之前”。

![修复后的默认路径。请求没有可读缓冲区时切到下一个请求，取得新输入后再次检查。](assets/iterator.svg)

### 4.1 先找到可读缓冲区

以下是补丁中的入口逻辑，省略了英文注释。

```cpp
while (!reach_end_ && (curr_buffer_idx_ >= curr_buffer_cnt_)) {
  if (++curr_request_idx_ >= request_count_) {
    reach_end_ = true;
    return false;
  }
  auto& response = (*responses_)[curr_request_idx_];
  RESPOND_AND_SET_NULL_IF_ERROR(
      &response,
      TRITONBACKEND_RequestInput(
          requests_[curr_request_idx_], input_name_, &curr_input_));
  RESPOND_AND_SET_NULL_IF_ERROR(
      &response, TRITONBACKEND_InputPropertiesForHostPolicy(
                     curr_input_, host_policy_, nullptr, nullptr, nullptr,
                     nullptr, nullptr, &curr_buffer_cnt_));
  curr_buffer_idx_ = 0;
}
if (reach_end_) {
  return false;
}
```

1. **检查当前请求。** `idx=1, cnt=1` 表示已读完，`idx=0, cnt=0` 表示从一开始就没有数据。两者都应该向后寻找。若 `idx=1, cnt=2`，仍有第二个缓冲区，索引不会跳到下一请求。
2. **推进并检查边界。** 每轮先执行 `++curr_request_idx_`，达到 `request_count_` 就设置结束标记并返回。数组访问发生在检查之后。每轮至少前进一个请求，所以连续空输入和全空批次都能结束。
3. **保留原始映射。** 按新请求索引取得响应对象，再按 `input_name_` 取得同名输入。B 仍在请求数组中，C 对应的请求索引仍为 2。B 的其他特征照常处理。
4. **更新当前输入的缓冲区数。** 继续使用同一 Host Policy，读取新请求的 `curr_buffer_cnt_`，不能沿用上一请求的值。
5. **把缓冲区索引重置为 0。** 每个请求都从自己的第 0 个缓冲区开始。若新请求仍为空，`while` 会再执行一轮。只用 `if` 会漏掉连续空输入。
6. **处理已经结束的迭代器。** 若进入函数时 `reach_end_` 已为真，循环会被跳过，随后的检查仍然返回 `false`，避免再次读取。

仅删除原来的 `curr_buffer_idx_ >= curr_buffer_cnt_` 判断会让代码尝试读取空输入的第 0 个缓冲区。补丁同时保留了读取前的有效性检查和继续遍历的能力。

### 4.2 取出数据后不再提前切换请求

读取有效缓冲区的 API 保持不变。读取后执行以下代码。

```cpp
++curr_buffer_idx_;
input->start_request_idx_ = curr_request_idx_;
input->end_request_idx_ = curr_request_idx_;
if (!coalesce_request_input_) {
  return true;
}
```

原来这个分支还会尝试提前切换到下一个请求。现在所有非合并路径都在下一次调用入口统一推进。开启合并时，后半段原有的 [连续内存合并循环][coalesce] 仍按地址、内存类型和设备编号判断能否扩展当前块。它可以在返回最后一块有效数据时设置 `reach_end_ = true`，下次调用才返回 `false`。

### 4.3 逐次对照修复后的状态

| 调用 | 函数内部行为 | 返回给外层 | 外层累计字节偏移 |
|---|---|---|---:|
| 第 1 次 | A 的 `0 < 1`，直接读取 A | `true`，请求 0 | 12 |
| 第 2 次，第 1 轮 | A 已读完，切换到 B。B 为 `0/0`，继续循环 | 尚未返回 | 12 |
| 第 2 次，第 2 轮 | 切换到 C。C 为 `0/1`，退出循环并读取 | `true`，请求 2 | 20 |
| 第 3 次 | C 已读完，切换到 D 并读取 | `true`，请求 3 | 24 |
| 第 4 次 | D 已读完，请求索引递增为 4，达到上界 | `false` | 24 |

关键是第二次调用。B 和 C 的检查发生在**同一次** `GetNextContiguousInput` 调用里，外层不会收到表示终止的中间结果。B 没有数据，字节偏移保持 12，C 恰好从第 12 字节开始写。既无需补零，也无需修改模型的分段规则。

### 4.4 哪些路径发生变化

| 输入顺序 | 原版默认路径 | 原版开启连续合并 | 补丁版 |
|---|---|---|---|
| 全部非空 | 正常 | 正常 | 正常 |
| 空、A、C | 漏掉 A、C | 漏掉 A、C | 读取 A、C |
| A、空、C | 漏掉 C | 内部循环可越过空输入 | 读取 A、C |
| A、空、空、D | 漏掉 D | 内部循环可越过空输入 | 读取 A、D |
| A、C、空 | 无后继数据遗漏 | 无后继数据遗漏 | 读取 A、C |
| 全部为空 | 没有数据可拷贝 | 没有数据可拷贝 | 没有数据可拷贝 |

表中假定进入复制路径，输入属性查询成功。请求索引单调递增，每个缓冲区最多被顺序处理一次，遍历复杂度仍为 `O(请求数 + 缓冲区数)`。补丁没有增加数据缓冲区，也没有改动 CUDA Kernel、目标偏移累加、动态调度和输出拆分。

## 5. 如何复现和验证

### 5.1 固定版本与运行命令

| 组件 | r25.11 提交 | 本次用途 |
|---|---|---|
| [Server 2.63.0][server] | `f30b53f554bfcf5d4792b744db9292eec695e5f9` | 核对版本和请求入口 |
| [Core][core] | `0e256c102549aeffac4c795ae3ec531fb970ac61` | 后端 API 头文件、校验和调度逻辑 |
| [Backend][backend] | `3901aa5e51a86ada253ae9ce44f82bcb81fe08b2` | 编译原版和补丁版输入收集器 |
| [Common][common] | `c09e98a47d721fea51913eb3737d37a45d34b431` | 公共头文件及 Batch Input 定义 |

在 Linux 下准备 Bash、Git、支持 C++17 的 g++ 和可访问 GitHub 的网络。从本文所在仓库根目录执行以下命令。

```bash
bash triton/repro/check.sh
```

[脚本](repro/check.sh)会在临时目录拉取固定提交的 Backend、Core、Common，编译原版，校验预期失败，再应用[补丁](skip-empty.patch)并重新编译。脚本自行清理临时目录，不改动已有的 Triton 检出目录。预期的三个汇总行依次为

```text
28/72 mismatches
0/72 mismatches
0/26232 mismatches
```

原版测试程序预期返回 1。脚本检查原版是否按预期复现、补丁版是否全部通过，三个检查均成功时脚本返回 0。

### 5.2 如何读测试结果

[CPU 用例](repro/test.cc)编译真实的 `backend_input_collector.cc` 和对应的头文件。测试程序提供请求 API、内存分配和 CPU 复制替身，使用 `memcpy` 传输数据。它通过比较完整的目标数组检测少写、重复或乱序。没有启动服务，也没有执行模型、动态调度或自动偏移量生成。

测试日志中的字母是**用例编码**，独立于前文四个请求的名称。这里 `A=[101]`、`B=[202]`、`E=[]`、`M=[301,302]`，M 的两个元素分属两个缓冲区。下表为传入目标缓冲区且关闭连续合并的结果。

| 用例 | 期望 | 原版预填 -11 | 原版预填 -22 | 补丁版，两种预填 |
|---|---|---|---|---|
| AB | `[101,202]` | `[101,202]` | `[101,202]` | `[101,202]` |
| EAB | `[101,202]` | `[-11,-11]` | `[-22,-22]` | `[101,202]` |
| AEB | `[101,202]` | `[101,-11]` | `[101,-22]` | `[101,202]` |
| ABE | `[101,202]` | `[101,202]` | `[101,202]` | `[101,202]` |

- 基础测试覆盖 9 种排列、2 种缓冲区策略、2 种连续合并设置及 2 个预填值，共 72 例。原版 28 例不符，补丁版全部通过。该比例不能用于推算生产故障概率。
- 扩展测试枚举批次大小 1 至 7，每个请求取空、单缓冲区或双缓冲区三种状态。共 3,279 种序列，乘以上述 8 种组合得到 26,232 例。用位置相关的数值检查请求顺序，补丁版全部通过。
- 另外在 r25.11 通过了 `git apply --check`、`git diff --check`，并用 CPU 配置构建出 `libtritonbackendutils.a`。脚本仅执行组件测试，不负责构建完整公共库。此前在 [Backend main 快照][main] 的扩展 CPU 测试中也进行了 ASan 和 UBSan 检查，未发现异常，未启用泄漏检测。

## 6. 这条退出条件从何时开始存在

| 时间 | 证据和变化 |
|---|---|
| 2021-07-21 | [Backend PR #29][pr29] 引入跨请求迭代器。当时函数入口只检查 `reach_end_`。 |
| 2021-09-29 | [Server 2.14.0 / 21.09][r2109] 对应的[旧实现][old]可以越过批中空输入。 |
| 2021-10-08 | [Backend PR #42 对应提交 f813b57e][pr42] 将跨请求连续内存合并改为默认关闭，并新增 `curr_buffer_idx_ >= curr_buffer_cnt_` 时直接返回的条件。 |
| 2021-10-28 | [Server 2.15.0 / 21.10][r2110] 是首个默认引用这个版本 Backend 的正式版。[构建脚本][tag]根据容器版本选择分支，并将其用于[公共 Backend][component]。 |
| r25.11 至本次检查 | r25.11 仍可复现。截至 2026-12-24，距该提交已超过五年。[检查过的 main 快照][main]也保留了同一判断。 |

历史对照中，r21.09 的收集器源码和头文件与 [#42 的父提交][parent] 逐字节一致。r21.10 指向 #42 的合并提交。当时 [Core 位于 Server 仓库][oldappend]，同样会跳过零字节缓冲区。[同期 TensorFlow 后端][oldtf]采用默认收集参数，并通过[指定目标缓冲区的路径][oldtfcopy]复制数值输入。

| 历史收集器 | 默认参数下结果不符 | `[101]`、`[]`、`[202]` 的合批结果 |
|---|---:|---|
| r21.09 | 0/20 | 两次均为 `[101,202]` |
| r21.10 | 12/20 | 分别为 `[101,-11]` 和 `[101,-22]` |

历史实验使用各自的收集器源码和头文件、CPU 测试替身以及兼容的其他依赖，未运行历史容器。旧迭代器会直接尝试读取首个请求的第 0 个缓冲区，历史对照只选取批首非空的 5 种排列。**不能由此推出旧版对批首为空也安全。** 本文附带的脚本固定验证 r25.11。

## 7. 如何排查和上线

### 7.1 先验证线上是否走到了这条路径

1. 核对实际运行的模型配置、后端插件和编译时使用的公共 Backend 版本。自定义后端可能有自己的拼接实现。
2. 按请求 ID 固定两个非空样本和一个空样本，先单独推理，再比较空样本位于首、中、尾的批次。确认其他输入形状也满足合批条件。
3. 在后端执行入口记录实际请求顺序、输入名、Shape 和缓冲区数。复制完成并同步后，比较合批数据与预期拼接。优先使用合成特征，不在生产日志中写入用户原始特征。
4. 比较同一非空样本的特征与打分。若没混批或特征已完整写入，继续检查分段索引、模型中的跨样本运算和数值精度。

### 7.2 临时规避的代价

| 方案 | 能解决什么 | 需要确认的代价 |
|---|---|---|
| 保留 Ragged 格式，暂时让每次执行只含一个请求 | 消除这里的跨请求漏拷贝条件 | 实际生效配置和执行批次，吞吐量、排队延迟。仅设排队延迟为 0 仍可能合批 |
| 按空特征隔离批次 | 保留部分动态合批能力 | 多个变长特征需要逐个考虑空值分布。仅按“任一输入为空”分组仍可能混合某个特征的空与非空请求 |
| 关闭某个输入的 `allow_ragged_batch` | 普通动态合批通常会分开不同长度的输入 | 若模型原本接收一维展平输入，两份长度 3 的输入可能从 `[6]` 变成 `[2,3]`，模型可能加载失败或分段逻辑失效，合批率也可能下降 |
| 对空序列补一个值 | 能提供实际缓冲区 | `[]` 变成 `[0]` 会改变长度和偏移。只有模型支持相应 Padding ID、Mask 或真实长度且已验证等价时才可使用 |
| 打补丁并重建受影响插件 | 保留空序列和原有输入布局 | 必须验证实际加载的插件含修复，并回归 GPU、异步复制和异常路径 |

Triton 通用动态合批没有自动为所有特征补齐的配置开关。开启连续内存合并也不能处理原版批首为空的情况。

### 7.3 应用补丁和确认构建范围

以下命令从本文所在仓库根目录执行，`BACKEND` 指向单独检出的干净 r25.11 公共 Backend 仓库。

```bash
BACKEND=/path/to/triton-inference-server/backend
PATCH="$PWD/triton/skip-empty.patch"
git -C "$BACKEND" rev-parse HEAD
git -C "$BACKEND" apply --check "$PATCH" &&
  git -C "$BACKEND" apply "$PATCH" &&
  git -C "$BACKEND" diff --check &&
  git -C "$BACKEND" diff --stat
```

预期只有 `src/backend_input_collector.cc` 变化，新增和删除各 19 行。补丁的 SHA-256 为 `6a7fd38fe37dc16e8525fcaa658ef0e89bdbf2fdd10d0f954db6d6266feb6357`。

**源码改动仅在公共 Backend。** 无需为这项逻辑修改 Server、Core、Common、模型或配置。r25.11 的 [CMake 目标][cmake]将收集器编入 `triton-backend-utils`。若具体推理后端静态链接此库，须让它从已打补丁的公共 Backend 构建并重新链接，部署新的后端插件。只替换构建目录中的 `.a` 不会更新已上线的 `.so`。特别注意 [Server 构建脚本传入的 Backend 版本][build]，避免构建过程再次拉取未修改的上游代码。

上线前至少回归多特征、分散缓冲区、连续空输入、CPU/GPU 混合内存、异步复制和真实模型输出。补丁沿用原有错误处理宏，需单独验证请求输入查询失败、错误响应归属和取消场景。灰度时按请求 ID 比较结果，并观察实际批大小、吞吐、P99 和错误率，保留旧插件或镜像用于回滚。

**判断修复是否生效的直接证据**是空输入后面的非空特征已经完整写入正确位置。仅看服务成功率，无法发现这类静默漏拷贝。

[server]: https://github.com/triton-inference-server/server/tree/f30b53f554bfcf5d4792b744db9292eec695e5f9
[core]: https://github.com/triton-inference-server/core/tree/0e256c102549aeffac4c795ae3ec531fb970ac61
[backend]: https://github.com/triton-inference-server/backend/tree/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2
[common]: https://github.com/triton-inference-server/common/tree/c09e98a47d721fea51913eb3737d37a45d34b431
[iterator]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L42-L137
[process]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L216-L253
[coalesce]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L100-L136
[fast]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L260-L291
[bounds]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L441-L459
[counts]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L1055-L1082
[withzero]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/src/backend_input_collector.cc#L947-L981
[default]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/include/triton/backend/backend_input_collector.h#L58-L66
[cmake]: https://github.com/triton-inference-server/backend/blob/3901aa5e51a86ada253ae9ce44f82bcb81fe08b2/CMakeLists.txt#L95-L114
[dims]: https://github.com/triton-inference-server/server/blob/f30b53f554bfcf5d4792b744db9292eec695e5f9/docs/user_guide/model_configuration.md#L245-L254
[zero]: https://github.com/triton-inference-server/server/blob/f30b53f554bfcf5d4792b744db9292eec695e5f9/qa/L0_infer_zero/infer_zero_test.py#L60-L149
[ragged]: https://github.com/triton-inference-server/server/blob/f30b53f554bfcf5d4792b744db9292eec695e5f9/docs/user_guide/ragged_batching.md#L30-L82
[http]: https://github.com/triton-inference-server/server/blob/f30b53f554bfcf5d4792b744db9292eec695e5f9/src/http_server.cc#L2517-L2520
[build]: https://github.com/triton-inference-server/server/blob/f30b53f554bfcf5d4792b744db9292eec695e5f9/build.py#L586-L598
[append]: https://github.com/triton-inference-server/core/blob/0e256c102549aeffac4c795ae3ec531fb970ac61/src/infer_request.cc#L1665-L1674
[properties]: https://github.com/triton-inference-server/core/blob/0e256c102549aeffac4c795ae3ec531fb970ac61/src/backend_model.cc#L1725-L1760
[shape]: https://github.com/triton-inference-server/core/blob/0e256c102549aeffac4c795ae3ec531fb970ac61/src/backend_model.cc#L804-L823
[scheduler]: https://github.com/triton-inference-server/core/blob/0e256c102549aeffac4c795ae3ec531fb970ac61/src/dynamic_batch_scheduler.cc#L549-L563
[pr29]: https://github.com/triton-inference-server/backend/commit/b5b0f4a12f3f357c870f987d8a751c2c8fb3caef
[r2109]: https://github.com/triton-inference-server/server/releases/tag/v2.14.0
[old]: https://github.com/triton-inference-server/backend/blob/f78b68b80eb33cf7632b4f6baad42b5ff5efc211/src/backend_input_collector.cc#L60-L110
[pr42]: https://github.com/triton-inference-server/backend/commit/f813b57e6597bffd0713fbf8b20c2f0290e5f197
[r2110]: https://github.com/triton-inference-server/server/releases/tag/v2.15.0
[tag]: https://github.com/triton-inference-server/server/blob/v2.15.0/build.py#L1402-L1412
[component]: https://github.com/triton-inference-server/server/blob/v2.15.0/build.py#L1487-L1492
[main]: https://github.com/triton-inference-server/backend/blob/c92e0b518b0f0b8775c300005aa627b37963504e/src/backend_input_collector.cc#L62-L98
[parent]: https://github.com/triton-inference-server/backend/commit/33c5940341590a982167aaf897573c4dfd2a3cf4
[oldappend]: https://github.com/triton-inference-server/server/blob/v2.15.0/src/core/infer_request.cc#L823-L831
[oldtf]: https://github.com/triton-inference-server/tensorflow_backend/blob/a5375586a4451d40d302859f4e0b4d9b7110523d/src/tensorflow.cc#L1685-L1710
[oldtfcopy]: https://github.com/triton-inference-server/tensorflow_backend/blob/a5375586a4451d40d302859f4e0b4d9b7110523d/src/tensorflow.cc#L1806-L1814
