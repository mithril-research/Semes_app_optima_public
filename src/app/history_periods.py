"""Inclusive unions of browser-selected periods, using browser timestamp semantics."""
import datetime as dt
import json
import math


class HistoryPeriods:
    def __init__(self, encoded, timezone='UTC', offset=0):
        ranges = json.loads(encoded)
        if not isinstance(ranges, list) or not 1 <= len(ranges) <= 128:
            raise ValueError('조회기간은 1~128개가 필요합니다.')
        self.ranges = []
        for value in ranges:
            if (not isinstance(value, list) or len(value) != 2 or
                any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or abs(n) > 8640000000000000 for n in value) or value[0] > value[1]):
                raise ValueError('조회기간의 시작·종료를 확인하세요.')
            self.ranges.append(tuple(value))
        if not isinstance(offset, int) or abs(offset) > 840:
            raise ValueError('조회 시간대를 확인하세요.')
        self.key = (tuple(sorted(self.ranges)), timezone, offset)
        self.offset = offset
        self.zone = None
        if timezone:
            try:
                from zoneinfo import ZoneInfo
                self.zone = ZoneInfo(timezone)
            except (ImportError, KeyError, ValueError):
                try:
                    import pytz
                    self.zone = pytz.timezone(timezone)
                except (ImportError, KeyError):
                    pass

    def matches(self, row, parser):
        value = parser(str(row.get('ts') or '').replace('Z', '+00:00'))
        if value is None:
            return False
        try:
            if value.tzinfo is None:
                if self.zone is not None:
                    value = self.zone.localize(value, is_dst=True) if hasattr(self.zone, 'localize') else value.replace(tzinfo=self.zone)
                else:
                    value = value.replace(tzinfo=dt.timezone(dt.timedelta(minutes=-self.offset)))
            elapsed = value.astimezone(dt.timezone.utc) - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
            stamp = elapsed.days * 86400000 + elapsed.seconds * 1000 + elapsed.microseconds // 1000
            return any(start <= stamp <= end for start, end in self.ranges)
        except (ValueError, OverflowError, OSError):
            return False
