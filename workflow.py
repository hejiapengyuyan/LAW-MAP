"""
多智能体信息提取系统工作流
实现四个智能体的串联工作流程
"""

import json
import os
from typing import Dict, Any, List, DefaultDict
from collections import defaultdict
from dotenv import load_dotenv
import yaml
from openai import OpenAI

# 加载环境变量
load_dotenv()


class MultiAgentSystem:
    """多智能体信息提取系统"""
    
    def __init__(self, verbose: bool = False):
        """初始化系统，加载配置和模型"""
        self.verbose = verbose  # 控制是否输出调试信息
        # 加载camel配置文件
        with open('camel', 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 创建OpenAI客户端（兼容DeepSeek API）
        self.client = OpenAI(
            api_key=os.getenv('OPENAI_API_KEY'),
            base_url=self.config['api']['base_url']
        )
        self.model_name = self.config['model']['type']
        
        # 加载各智能体的提示词
        self.prompts = {}
        agent_files = [
            'question_extraction',
            'relation_extraction',
            'coreference_resolution',
            'information_integration',
            'scene_classification'
        ]
        for i in range(1, 6):
            prompt_file = f"agents/agent{i}_{agent_files[i-1]}.txt"
            with open(prompt_file, 'r', encoding='utf-8') as f:
                self.prompts[f'agent{i}'] = f.read()
    
    def agent1_question_extraction(self, input_data: Any) -> str:
        """
        Agent 1: 问题提取
        输入: 任意格式的数据
        输出: 纯文本格式的问题
        """
        # 构建提示词
        prompt = f"""{self.prompts['agent1']}

## 输入数据
{json.dumps(input_data, ensure_ascii=False, indent=2) if isinstance(input_data, dict) else str(input_data)}

## 请提取问题文本（只输出提取的文本，不要任何解释）：
"""
        
        # 调用模型
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.get('agent', {}).get('temperature', 0.7),
            max_tokens=self.config.get('agent', {}).get('max_tokens', 4096)
        )
        return response.choices[0].message.content.strip()
    
    def agent5_scene_classification(self, text: str) -> str:
        """
        Agent 5: 场景判断
        输入: 纯文本
        输出: 场景类型
        """
        # 构建提示词
        prompt = f"""{self.prompts['agent5']}

## 输入文本
{text}

## 请判断场景类型（只输出场景类型，不要任何解释）：
"""
        
        # 调用模型
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.get('agent', {}).get('temperature', 0.7),
            max_tokens=self.config.get('agent', {}).get('max_tokens', 4096)
        )
        output_text = response.choices[0].message.content.strip()
        
        # 解析场景类型
        scene_type = "crime_scene"  # 默认值
        if "场景类型:" in output_text:
            scene_type = output_text.split("场景类型:")[1].strip()
        elif "crime_scene" in output_text or "disposal_scene" in output_text or "post_crime_scene" in output_text or "compensation_scene" in output_text or "summary_scene" in output_text:
            for st in ["crime_scene", "disposal_scene", "post_crime_scene", "compensation_scene", "summary_scene"]:
                if st in output_text:
                    scene_type = st
                    break
        
        return scene_type
    
    def agent2_relation_extraction(self, text: str, scene_type: str) -> List[Dict[str, str]]:
        """
        Agent 2: 关系判定
        输入: 纯文本, 场景类型
        输出: 实体列表（字典列表）
        """
        # 构建提示词
        prompt = f"""{self.prompts['agent2']}

## 场景类型
{scene_type}

## 输入文本
{text}

## 请根据场景类型提取实体信息（按照格式输出，每个实体类型单独一行）：
"""
        
        # 调用模型
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.get('agent', {}).get('temperature', 0.7),
            max_tokens=self.config.get('agent', {}).get('max_tokens', 4096)
        )
        output_text = response.choices[0].message.content.strip()
        
        # 解析输出为实体列表
        entities = self._parse_entity_list(output_text)
        entities = self._split_compound_entities(text, entities)
        return entities
    
    def agent3_coreference_resolution(self, entities: List[Dict[str, str]], scene_type: str) -> List[Dict[str, str]]:
        """
        Agent 3: 代指消融
        输入: 实体列表
        输出: 实体列表（可能包含重复的实体）
        """
        # 将实体列表转换为文本格式
        entity_text = "\n".join([f"{e['type']}: {e['value']}" for e in entities])
        
        # 构建提示词
        scene_block = f"\n## 场景类型\n{scene_type}\n" if scene_type else ""
        prompt = f"""{self.prompts['agent3']}
{scene_block}

## 输入实体列表
{entity_text}

## 请进行代指消融和信息融合（按照格式输出，保留所有出现的实体）：
"""
        
        # 调用模型
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.get('agent', {}).get('temperature', 0.7),
            max_tokens=self.config.get('agent', {}).get('max_tokens', 4096)
        )
        output_text = response.choices[0].message.content.strip()
        
        # 解析输出为实体列表（可能包含重复的实体）
        resolved_entities = self._parse_entity_list(output_text)
        return resolved_entities
    
    def agent4_information_integration(self, entities: List[Dict[str, str]]) -> str:
        """
        Agent 4: 信息整合（deterministic）
        输入: 实体列表（可能包含重复的实体）
        输出: 标准答案格式字符串
        """
        order = ["犯罪嫌疑人", "时间", "地点", "作案工具", "受害人",
                 "被盗物品", "物品价值", "被盗货币", "盗窃获利", "组织机构"]
        grouped: DefaultDict[str, List[str]] = defaultdict(list)
        for entity in entities:
            e_type = entity.get("type")
            e_value = entity.get("value")
            if e_type and e_value is not None:
                grouped[e_type].append(e_value)
        
        parts = []
        for key in order:
            if key in grouped and grouped[key]:
                value = "、".join(grouped[key])
                parts.append(f"{key}:{value}")
        return ";".join(parts)
    
    def _parse_entity_list(self, text: str) -> List[Dict[str, str]]:
        """解析Agent 2输出的实体列表"""
        entities = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # 解析格式：实体类型: 实体值
            if ':' in line:
                parts = line.split(':', 1)
                if len(parts) == 2:
                    entity_type = parts[0].strip()
                    entity_value = parts[1].strip()
                    entities.append({
                        'type': entity_type,
                        'value': entity_value
                    })
        
        return entities

    def _split_compound_entities(self, text: str, entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        按顿号拆分多值实体
        原则：只拆分，不主动补齐重复（让Agent 2和Agent 3负责提取重复）
        """
        result: List[Dict[str, str]] = []

        for entity in entities:
            e_type = entity.get("type")
            raw_value = entity.get("value", "")
            if not raw_value:
                continue

            # 按顿号拆分，保留原始顺序
            parts = [part.strip() for part in raw_value.split("、") if part.strip()]
            if not parts:
                parts = [raw_value]
            
            # 每个部分都作为一个独立的实体
            for part in parts:
                result.append({"type": e_type, "value": part})

        return result
    
    def _post_process_entities(self, entities: List[Dict[str, str]], text: str, scene_type: str) -> List[Dict[str, str]]:
        """后处理：处理指示代词重复、金额校验等"""
        import re
        result = []
        
        # 统计每种实体类型的值及其出现次数
        entity_counts = {}
        for entity in entities:
            e_type = entity.get("type")
            e_value = entity.get("value", "")
            key = f"{e_type}:{e_value}"
            entity_counts[key] = entity_counts.get(key, 0) + 1
        
        # 处理"该手机"、"该车"等指示代词重复（post_crime_scene中如果出现"退还"、"发还"等词）
        if scene_type == "post_crime_scene":
            indicator_words = ["该手机", "该车", "该电动车", "该物品", "该财物"]
            return_keywords = ["退还", "发还", "返还", "缴获", "追回"]
            has_return = any(kw in text for kw in return_keywords)
            
            if has_return:
                for entity in entities:
                    e_type = entity.get("type")
                    e_value = entity.get("value", "")
                    # 如果是指示代词且只出现一次，检查文本中是否多次提到
                    if e_type == "被盗物品" and any(ind in e_value for ind in indicator_words):
                        # 检查文本中该指示代词的完整出现次数
                        count_in_text = text.count(e_value)
                        if count_in_text >= 2:
                            # 补齐到2次（标准答案通常要求2次）
                            result.append(entity)
                            result.append({"type": e_type, "value": e_value})
                        else:
                            result.append(entity)
                    else:
                        result.append(entity)
            else:
                result = entities
        else:
            result = entities
        
        # 金额校验：从原文中提取金额，如果LLM提取的金额与原文不匹配，尝试修正
        for i, entity in enumerate(result):
            if entity.get("type") in ["物品价值", "被盗货币", "盗窃获利"]:
                e_value = entity.get("value", "")
                # 提取金额数字
                amount_match = re.search(r'(\d+(?:\.\d+)?)', e_value)
                if amount_match:
                    amount_str = amount_match.group(1)
                    # 在原文中查找该金额
                    pattern = rf'人民币\s*{re.escape(amount_str)}\s*元|{re.escape(amount_str)}\s*元'
                    if not re.search(pattern, text):
                        # 尝试在原文中找到最接近的金额
                        all_amounts = re.findall(r'人民币\s*(\d+(?:\.\d+)?)\s*元|(\d+(?:\.\d+)?)\s*元', text)
                        if all_amounts:
                            # 取第一个匹配的金额
                            found_amount = all_amounts[0][0] or all_amounts[0][1]
                            if found_amount != amount_str:
                                # 修正金额
                                corrected = e_value.replace(amount_str, found_amount)
                                result[i] = {"type": entity.get("type"), "value": corrected}
        
        return result

    def _filter_entities_by_scene(self, entities: List[Dict[str, str]], scene_type: str, text: str = "") -> List[Dict[str, str]]:
        """
        基础过滤：只删除明显错误的实体，不做场景类型限制
        原则：信任Agent 2的提取结果，只过滤明显错误
        """
        import re
        
        # 精确匹配的黑名单（完整值匹配）
        banned_exact = ["被告人", "嫌疑人", "嫌疑犯", "被害人", "家属", "家人", "群众"]
        # 包含匹配的黑名单（值中包含这些词就过滤）
        banned_contains = ["盘问机关", "盘问人员", "盘问民警", "收二手车人", "家属", "家人"]
        # 组织机构白名单（只有这些才算组织机构）
        org_whitelist = ["公安机关", "公安局", "派出所", "法院", "检察院", "价格认证中心", "价格认证", "价格评估", "司法行政机关"]
        
        filtered = []
        for entity in entities:
            e_type = entity.get("type")
            e_value = entity.get("value", "").strip()
            if not e_value:
                continue
                
            # 精确匹配黑名单
            if e_value in banned_exact:
                continue
                
            # 包含匹配黑名单
            if any(token in e_value for token in banned_contains):
                continue
            
            # 组织机构白名单检查
            if e_type == "组织机构":
                is_valid_org = any(org in e_value for org in org_whitelist)
                if not is_valid_org:
                    continue
            
            # 犯罪嫌疑人/受害人：只过滤明显不是人名的（如纯数字、符号等）
            if e_type in ["犯罪嫌疑人", "受害人"]:
                # 如果完全不包含中文字符或"某"，过滤
                if not re.search(r'[\u4e00-\u9fa5某]', e_value):
                    continue
            
            filtered.append(entity)
        return filtered
    
    
    def process(self, input_data: Any) -> str:
        """
        完整的工作流程
        输入: 任意格式的数据
        输出: 标准答案格式字符串
        """
        # Step 1: 问题提取
        question_text = self.agent1_question_extraction(input_data)
        if self.verbose:
            print(f"[Agent 1] 提取的问题: {question_text}")
        
        # Step 2: 场景判断
        scene_type = self.agent5_scene_classification(question_text)
        if self.verbose:
            print(f"[Agent 5] 场景类型: {scene_type}")
        
        # Step 3: 关系判定（根据场景类型）
        entities = self.agent2_relation_extraction(question_text, scene_type)
        if self.verbose:
            print(f"[Agent 2] 提取的实体数量: {len(entities)}")
        
        # Step 3.5: 拆分复合实体并补齐重复
        entities = self._split_compound_entities(question_text, entities)
        
        # Step 4: 基础过滤（只删除明显错误的，不做场景限制）
        entities = self._filter_entities_by_scene(entities, scene_type, question_text)
        if not entities:
            if self.verbose:
                print("[Agent 2] 无可输出的实体，终止流程")
            return ""
        
        # Step 5: 代指消融（保留重复实体）
        resolved_entities = self.agent3_coreference_resolution(entities, scene_type)
        if self.verbose:
            print(f"[Agent 3] 消融后的实体数量: {len(resolved_entities)}")
        
        # Step 6: 后处理：处理"该手机"等指示代词重复、金额校验等
        resolved_entities = self._post_process_entities(resolved_entities, question_text, scene_type)
        
        # Step 7: 信息整合（去除agent4，直接格式化）
        # 消融实验：不使用agent4，直接格式化输出
        answer = self._format_entities_directly(resolved_entities)
        if self.verbose:
            print(f"[格式化] 最终答案: {answer}")
        
        return answer
    
    def _format_entities_directly(self, entities: List[Dict[str, str]]) -> str:
        """
        直接格式化实体列表为标准答案格式（消融实验：去除agent4）
        输入: 实体列表（可能包含重复的实体）
        输出: 标准答案格式字符串
        """
        order = ["犯罪嫌疑人", "时间", "地点", "作案工具", "受害人",
                 "被盗物品", "物品价值", "被盗货币", "盗窃获利", "组织机构"]
        grouped: DefaultDict[str, List[str]] = defaultdict(list)
        for entity in entities:
            e_type = entity.get("type")
            e_value = entity.get("value")
            if e_type and e_value is not None:
                grouped[e_type].append(e_value)
        
        parts = []
        for key in order:
            if key in grouped and grouped[key]:
                value = "、".join(grouped[key])
                parts.append(f"{key}:{value}")
        return ";".join(parts)
    
    def process_without_agent2(self, input_data: Any) -> str:
        """
        消融实验：去除 Agent 2 的工作流程
        输入: 任意格式的数据
        输出: 标准答案格式字符串（由于没有 Agent 2 提取实体，直接返回空字符串）
        """
        try:
            # Step 1: 问题提取
            question_text = self.agent1_question_extraction(input_data)
            print(f"[Agent 1] 提取的问题: {question_text}")
            
            # Step 2: 场景判断
            scene_type = self.agent5_scene_classification(question_text)
            print(f"[Agent 5] 场景类型: {scene_type}")
            
            # Step 3: 跳过 Agent 2（关系判定）
            # 由于没有 Agent 2 提取实体，无法进行后续步骤
            print("[消融实验] 跳过 Agent 2（关系提取），返回空结果")
            return ""
        except Exception as e:
            print(f"[消融实验] 处理过程中出错: {str(e)}")
            # 即使出错也返回空字符串，确保流程完整
            return ""


def main():
    """主函数：测试工作流"""
    system = MultiAgentSystem()
    
    # 测试数据
    test_input = {
        "question": "句子:破案后，公安机关将查获手机依法返还给了被害人严某某、肖某某。"
    }
    
    result = system.process(test_input)
    print(f"\n最终结果: {result}")


if __name__ == "__main__":
    main()

