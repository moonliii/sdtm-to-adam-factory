import os
import re
import fitz  # PyMuPDF
from typing import Dict, List
import json

# 正则模式常量（避免内联 raw string 中的特殊字符问题）
_RE_CN_TOC = re.compile(r'表\s*([\d\.]+)\s*(.+?)\.*\s*(\d+)\Z')
_RE_EN_TABLE = re.compile(r'Table\s+([\d\-\.]+)\s+(.+?)\.*\s+(\d+)\s*\Z')
_RE_EN_FIGURE = re.compile(r'Figure\s+([\d\-\.]+)\s+(.+?)\.*\s+(\d+)\s*\Z')
_RE_EN_PREFIX = re.compile(r'(Table|Figure)\s+([\d\-\.]+)\.\s*\Z')
_RE_CONT_LINE = re.compile(r'(.+?)\.*\s+(\d+)\s*\Z')
_RE_DOTS_TRAIL = re.compile(r'\.+\Z')
_RE_DOTS_ALL = re.compile(r'\.+')
_RE_BOOKMARK_TABLE = re.compile(r'(Table\s+[\d\-\.]+)\s+(.*)')
_RE_BOOKMARK_FIGURE = re.compile(r'(Figure\s+[\d\-\.]+)\s+(.*)')


class TFLShellParserV2:
    """重构的TFL Shell解析器 - 支持目录解析和PDF转图片"""

    def __init__(self, project_id: str):
        self.project_id = project_id
        self.images_dir = f"data/projects/{project_id}/tfl_images"
        os.makedirs(self.images_dir, exist_ok=True)

    def parse_and_convert(self, pdf_path: str, max_toc_pages: int = 15) -> Dict[str, List[int]]:
        """解析目录并转换PDF为图片"""
        table_mapping = self._parse_toc(pdf_path, max_toc_pages=max_toc_pages)
        self._convert_pdf_to_images(pdf_path)
        self._save_metadata(table_mapping)
        return table_mapping

    def manual_add_table(self, table_name: str, start_page: int, end_page: int = None) -> Dict[str, List[int]]:
        """手动添加表格映射"""
        metadata_path = os.path.join(self.images_dir, 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            table_mapping = metadata.get('table_mapping', {})
        else:
            table_mapping = {}
        if end_page is None:
            end_page = start_page
        table_mapping[table_name] = list(range(start_page, end_page + 1))
        self._save_metadata(table_mapping)
        return table_mapping

    def _parse_toc(self, pdf_path: str, max_toc_pages: int = 15) -> Dict[str, List[int]]:
        """解析PDF目录 — 支持中英文表格标题

        策略：
        1. 先尝试 pdfplumber 文本解析（适用于中文格式 PDF）
        2. 若结果不足，使用 PyMuPDF get_toc() 书签解析作为补充/回退
           （CDISC 标准 CSR 的 Chapter 14 附录表格通常仅存在于书签中）
        """
        toc_entries = self._parse_toc_from_text(pdf_path, max_toc_pages)

        # 书签回退：当文本解析结果较少时，用书签补充
        if len(toc_entries) < 5:
            bookmark_entries = self._parse_toc_from_bookmarks(pdf_path)
            for name, pages in bookmark_entries.items():
                if name not in toc_entries:
                    toc_entries[name] = pages

        return self._detect_multi_page_tables(toc_entries)

    def _parse_toc_from_bookmarks(self, pdf_path: str) -> Dict[str, List[int]]:
        """使用 PyMuPDF get_toc() 从 PDF 书签中提取 Table/Figure 条目"""
        toc_entries = {}
        try:
            doc = fitz.open(pdf_path)
            bookmarks = doc.get_toc()
            doc.close()
        except Exception:
            return toc_entries

        seen_ids = set()
        for _level, title, page in bookmarks:
            title = (title or "").strip()
            if not title or page < 1:
                continue
            if 'Supporting' in title:
                continue

            match = _RE_BOOKMARK_TABLE.match(title) or _RE_BOOKMARK_FIGURE.match(title)
            if not match:
                continue

            prefix = match.group(1).strip()
            name_part = match.group(2).strip()

            if prefix in seen_ids:
                continue
            seen_ids.add(prefix)

            full_name = "{} {}".format(prefix, name_part) if name_part else prefix
            toc_entries[full_name] = [page]

        return toc_entries

    def _parse_toc_from_text(self, pdf_path: str, max_toc_pages: int = 15) -> Dict[str, List[int]]:
        """从 PDF 文本中解析目录条目（PyMuPDF 方式，支持跨行格式）

        说明：此前版本依赖 pdfplumber；为降低环境依赖与提升可复现性，
        这里改为使用 PyMuPDF（fitz）直接抽取目录页文本。
        """
        toc_entries: Dict[str, List[int]] = {}

        try:
            doc = fitz.open(pdf_path)
        except Exception:
            return toc_entries

        pending_prefix = None
        try:
            for page_num in range(min(max_toc_pages, len(doc))):
                try:
                    text = doc[page_num].get_text("text")
                except Exception:
                    continue
                if not text:
                    continue

                for line in text.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue

                    # 中文格式: 表 1.1 表名...页码
                    m = _RE_CN_TOC.match(stripped)
                    if m:
                        pending_prefix = None
                        tid = m.group(1)
                        tname = _RE_DOTS_ALL.sub("", m.group(2)).strip()
                        toc_entries["表{} {}".format(tid, tname)] = [int(m.group(3))]
                        continue

                    # 英文单行: Table 14-1.01 Title ... 43
                    m = _RE_EN_TABLE.match(stripped)
                    if m:
                        pending_prefix = None
                        tid = m.group(1)
                        tname = _RE_DOTS_TRAIL.sub("", m.group(2)).strip()
                        toc_entries["Table {} {}".format(tid, tname)] = [int(m.group(3))]
                        continue

                    # 英文单行: Figure 14-1 Title ... 151
                    m = _RE_EN_FIGURE.match(stripped)
                    if m:
                        pending_prefix = None
                        fid = m.group(1)
                        fname = _RE_DOTS_TRAIL.sub("", m.group(2)).strip()
                        toc_entries["Figure {} {}".format(fid, fname)] = [int(m.group(3))]
                        continue

                    # 英文跨行第一行: "Table 11-1." 或 "Figure 9-1."
                    m = _RE_EN_PREFIX.match(stripped)
                    if m:
                        pending_prefix = (m.group(1), m.group(2))
                        continue

                    # 跨行第二行: 标题...页码
                    if pending_prefix:
                        m = _RE_CONT_LINE.match(stripped)
                        if m:
                            kind, tid = pending_prefix
                            title_text = _RE_DOTS_TRAIL.sub("", m.group(1)).strip()
                            toc_entries["{} {} {}".format(kind, tid, title_text)] = [int(m.group(2))]
                        pending_prefix = None
        finally:
            try:
                doc.close()
            except Exception:
                pass

        return toc_entries

    def _detect_multi_page_tables(self, toc_entries: Dict[str, List[int]]) -> Dict[str, List[int]]:
        """检测跨页表格"""
        sorted_tables = sorted(toc_entries.items(), key=lambda x: x[1][0])
        enhanced = {}

        for i, (table_name, pages) in enumerate(sorted_tables):
            start_page = pages[0]
            if i + 1 < len(sorted_tables):
                next_start_page = sorted_tables[i + 1][1][0]
                if next_start_page > start_page + 1:
                    page_range = list(range(start_page, next_start_page))
                else:
                    page_range = [start_page]
            else:
                page_range = [start_page]
            enhanced[table_name] = page_range

        return enhanced

    def _convert_pdf_to_images(self, pdf_path: str):
        """转换PDF页面为图片"""
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            image_path = os.path.join(self.images_dir, f"page_{page_num + 1}.png")
            # 增量转换：若图片已存在则跳过，便于断点续跑与重复实验。
            if os.path.exists(image_path) and os.path.getsize(image_path) > 1024:
                continue
            page = doc[page_num]
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat)
            pix.save(image_path)
        doc.close()

    def _save_metadata(self, table_mapping: Dict[str, List[int]]):
        """保存表格元数据"""
        metadata = {
            'table_mapping': table_mapping,
            'images_dir': self.images_dir
        }
        metadata_path = os.path.join(self.images_dir, 'metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def get_table_images(self, table_name: str) -> List[str]:
        metadata_path = os.path.join(self.images_dir, 'metadata.json')
        print(f"查找图片: {table_name}")
        print(f"元数据路径: {metadata_path}")
        print(f"元数据文件存在: {os.path.exists(metadata_path)}")

        if not os.path.exists(metadata_path):
            print("元数据文件不存在")
            return []

        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        table_mapping = metadata.get('table_mapping', {})
        print(f"可用表格: {list(table_mapping.keys())}")
        print(f"查找表格: {table_name}")

        page_nums = table_mapping.get(table_name, [])
        print(f"页码: {page_nums}")

        image_paths = []
        for page_num in page_nums:
            image_path = os.path.join(self.images_dir, f"page_{page_num}.png")
            print(f"检查图片: {image_path}, 存在: {os.path.exists(image_path)}")
            if os.path.exists(image_path):
                image_paths.append(image_path)

        print(f"找到图片: {image_paths}")
        return image_paths
