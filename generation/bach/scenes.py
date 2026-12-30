import argparse
from itertools import product
from pathlib import Path
import random

from .material import RANGES
from .score import GENRES, save_json


SCENES = (
    "清晨菜市场收起的蓝色雨布", "站台尽头被风吹歪的广告牌", "爸爸留下的一盒旧磁带", "口袋里两张过期的电影票",
    "大雪后结了冰的篮球场", "塘边停在芦苇上的蜻蜓", "夏天傍晚摇动的蒲扇", "厨房里一锅煮开的饺子",
    "最后一趟下山的缆车", "院子里那棵开始结果的枇杷树", "自行车后座绑着的向日葵", "屋檐下等雨停的白猫",
    "冬夜街角红薯摊的炉火", "操场边被雨打湿的校服", "修鞋铺墙上的旧挂钟", "办公室窗台盛开的仙人掌",
    "楼道里飘过的葱油香味", "楼顶水箱旁的月亮", "拆迁前一天的理发店", "公园长凳上半盘没下完的象棋",
    "耳机里断断续续的电流声", "过江轮渡上生锈的铁门", "夜班护士换下来的白鞋", "工厂食堂最后亮起的一盏灯",
    "窗外一列驶过田野的火车", "旧课本夹着的干花", "空荡礼堂里的钢琴", "酒店抽屉里没寄出的明信片",
    "晒衣绳上滴水的白衬衫", "弄堂深处卖冰棍的铃声", "早班地铁里摇晃的背包", "乐队排练室门口的汽水瓶",
    "校门口装满玻璃珠的铁盒", "雪地中两行深浅不同的脚印", "有一道裂纹的青花瓷碗", "漆成橘色的旧自行车",
    "搬家时找到的一枚铜钥匙", "铺在地板上的旧报纸", "清早广场上的一群鸽子", "日落时映在河面的塔吊",
    "出租屋里刚刚安好的窗帘", "窄巷里送饭的三轮车", "停电时点亮的生日蜡烛", "海边小店橱窗里褪色的帽子",
    "冬天玻璃窗上画的两颗星星", "奶奶用毛线织的小手套", "爷爷留在茶几上的老花镜", "远处传来的轮船汽笛声",
)
TURNS = (
    "多年未见的朋友终于重逢", "第一次鼓起勇气向家里报喜", "迟来的道歉", "学着独自过一个周末",
    "第一次约会时的笨拙和欢喜", "庆祝妹妹拿到了录取通知书", "深夜仍在等我回家的父母", "一场善意的误会",
    "想起小时候许下的愿望", "收拾行李重新出发", "向儿时居住的城市告别", "为毕业后各自奔忙的同学送上祝福",
    "学会接受平平常常的日子", "经历争吵后一起动手修好一件东西", "鼓起勇气唱出自己写的歌", "多年后才听懂的一句叮嘱",
    "在陌生城市里受到的照顾", "终于学会骑车那一瞬间的自由", "和父亲第一次像朋友一样聊天", "失散很久的宠物回到家",
    "很想挽留一个即将离开的人", "第一次登上舞台前的紧张", "偷偷为所爱的人准备的惊喜", "与旧日邻居共同保守的小秘密",
    "回忆第一次牵手", "下定决心结束没有结果的等待", "感谢平凡工作中的陪伴", "终于学会跟自己的缺点相处",
    "为一个小小胜利欢呼", "相隔千里的约定", "从一段低谷中渐渐恢复", "和老朋友约好明年再来",
)


def chinese(count, seed):
    rng = random.Random(seed)
    pairs = rng.sample(list(product(SCENES, TURNS)), count)
    data = []
    for i, (scene, story) in enumerate(pairs):
        genre = GENRES[i % len(GENRES)]
        data.append({"prompt": f"从{scene}写起，讲述{story}。用具体的动作推进故事，副歌要容易记住。",
                     "language": "Mandarin", "genre": genre, "minor": rng.random() < .38,
                     "bpm": rng.randint(*RANGES[genre]), "tonic": rng.choice(("C", "D", "Eb", "F", "G", "A", "Bb")),
                     "singer": rng.choice(("warm male lead", "clear female lead", "expressive female lead",
                                           "intimate male lead"))})
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=1536)
    p.add_argument("--seed", type=int, default=7341)
    args = p.parse_args()
    save_json(args.out, chinese(args.count, args.seed))


if __name__ == "__main__":
    main()
